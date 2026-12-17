"""Train one task using the selected native LLaVA tree and an ours expert bank.

Launch with plain torchrun DDP. Native preprocessing, optimizer and grouping
are retained; the official DeepSpeed WarmupLR policy is used without its engine.
"""
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OursArguments:
    ours_bank_in: Optional[str] = field(default=None)
    ours_task_name: str = field(default="")
    ours_router_memory: int = field(default=500)
    ours_router_seed: int = field(default=42)


class _NativeWarmupSchedulerMixin:
    """Match native zero3_offload.json, including its logarithmic warmup."""

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            from deepspeed.runtime.lr_schedules import WarmupLR
            self.lr_scheduler = WarmupLR(
                self.optimizer if optimizer is None else optimizer,
                warmup_min_lr=0.0, warmup_max_lr=self.args.learning_rate,
                warmup_num_steps=self.args.get_warmup_steps(num_training_steps))
            self._created_lr_scheduler = True
        return self.lr_scheduler


def _atomic_save(path, value, *, tensor=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(descriptor)
    try:
        if tensor:
            import torch
            torch.save(value, temporary)
        else:
            with open(temporary, "w") as destination:
                json.dump(value, destination, indent=2, sort_keys=True, allow_nan=False)
                destination.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _tensor_digest(tensors):
    import torch
    digest = hashlib.sha256()
    for name, value in sorted(tensors):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _expert_digests(bank):
    return [_tensor_digest((f"{name}.{kind}", getattr(projection, kind)[expert])
                           for name, projection in bank.projections.items()
                           for kind in ("A", "B"))
            for expert in range(bank.num_experts)]


def _cpu_state(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _hash_assets(metadata, file_sha256):
    hashes = {}
    for key in ("model_name_or_path", "vision_tower", "pretrain_mm_mlp_adapter"):
        root = Path(metadata[key])
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if path.is_file() and not any(part in (".cache", ".git") for part in path.parts):
                hashes[str(path.resolve())] = file_sha256(path)
    return hashes


def _source_hashes(native, file_sha256):
    import ours_core
    roots = (Path(__file__).resolve().parent, Path(ours_core.__file__).resolve().parent,
             Path(native.__file__).resolve().parents[1])
    return {str(path): file_sha256(path) for root in roots for path in sorted(root.rglob("*.py"))}


def _router_exemplars(dataset, processor, model, bank, tokenizer, memory, seed):
    import torch
    from PIL import Image
    from llava.mm_utils import process_images
    from ours_llava.model import router_features

    candidates = []
    for row_index, row in enumerate(dataset.list_data_dict):
        for turn_index, turn in enumerate(row["conversations"]):
            if turn["from"] == "human":
                if not isinstance(turn["value"], str):
                    raise ValueError("human conversation value must be a string")
                candidates.append((row_index, turn_index))
    if not candidates:
        raise ValueError("training JSON contains no human turns for router fitting")
    indices = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))[:memory]
    features, selected = [], []
    for candidate in indices.tolist():
        row_index, turn_index = candidates[candidate]
        row = dataset.list_data_dict[row_index]
        if "image" in row:
            path = Path(dataset.data_args.image_folder) / row["image"]
            with Image.open(path) as source:
                image = process_images([source.convert("RGB")], processor, model.config)[0]
        else:
            image = None
        features.append(router_features(model, bank, tokenizer, image,
                                        row["conversations"][turn_index]["value"]).cpu())
        selected.append({"row_index": row_index, "turn_index": turn_index,
                         "id": row.get("id"), "image": row.get("image")})
    return torch.stack(features), selected, len(candidates)


def _run(native, torch, transformers):
    from torch import distributed as dist
    from ours_core.router import RidgeRouter
    from ours_llava.model import (MODALITY_SLICES, attach_ours_llava,
                                 enable_frozen_gradient_checkpointing, file_sha256,
                                 load_base_llava, read_ours_checkpoint)

    parser = transformers.HfArgumentParser(
        (native.ModelArguments, native.DataArguments, native.TrainingArguments, OursArguments))
    model_args, data_args, args, ours = parser.parse_args_into_dataclasses()
    native.local_rank = args.local_rank
    if not ours.ours_task_name.strip() or ours.ours_router_memory < 1:
        raise ValueError("--ours_task_name and positive --ours_router_memory are required")
    if args.deepspeed or args.fsdp or args.sharded_ddp:
        raise ValueError("ours LLaVA supports plain torchrun DDP only, not DeepSpeed/FSDP/sharded DDP")
    if args.bits != 16 or args.lora_enable or model_args.previous_task_model_path:
        raise ValueError("ours uses unquantized native weights and --ours_bank_in, never PEFT/previous_task_model_path")
    if data_args.memory_data_path or model_args.tune_mm_mlp_adapter:
        raise ValueError("ours freezes the projector and does not replay training memory")
    if args.load_best_model_at_end or getattr(args, "resume_from_checkpoint", None):
        raise ValueError("stage continuation uses --ours_bank_in; native full-model resume/best-model loading is unsupported")
    if not data_args.data_path or not data_args.image_folder:
        raise ValueError("--data_path and --image_folder are required")
    # Force only method invariants; native optimizer/batch/epoch/LR settings survive.
    args.remove_unused_columns = False
    args.freeze_mm_mlp_adapter = True
    args.tune_mm_mlp_adapter = False
    args.use_im_start_end = model_args.mm_use_im_start_end
    model_args.freeze_backbone = True
    device = args.device  # HF initializes the torchrun process group here.
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    transformers.set_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_path = output / "ours_bank.pth"
    if final_path.exists() or (output / "provenance.json").exists():
        raise FileExistsError("refusing to overwrite a completed or previously attempted stage output")
    started = time.time()
    provenance = {"ok": False, "argv": sys.argv, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "world_size": world_size, "seed": args.seed, "router_seed": ours.ours_router_seed,
                  "training_arguments": args.to_dict(), "model_arguments": dataclasses.asdict(model_args),
                  "data_arguments": dataclasses.asdict(data_args), "ours_arguments": dataclasses.asdict(ours),
                  "environment": {distribution.metadata["Name"]: distribution.version
                                  for distribution in importlib.metadata.distributions()},
                  "runtime_environment": {key: os.environ.get(key) for key in
                                          ("PYTHONPATH", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID",
                                           "WORLD_SIZE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                           "NCCL_P2P_DISABLE")},
                  "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                  "gradient_checkpointing": "nonreentrant_decoder_eval" if args.gradient_checkpointing else "disabled"}
    published = False
    try:
        metadata = {"model_name_or_path": str(Path(model_args.model_name_or_path).resolve()),
                    "vision_tower": str(Path(model_args.vision_tower).resolve()) if model_args.vision_tower else "",
                    "pretrain_mm_mlp_adapter": str(Path(model_args.pretrain_mm_mlp_adapter).resolve())
                    if model_args.pretrain_mm_mlp_adapter else "",
                    "version": model_args.version, "model_max_length": args.model_max_length,
                    "padding_side": "right", "mm_projector_type": model_args.mm_projector_type,
                    "mm_vision_select_layer": model_args.mm_vision_select_layer,
                    "mm_vision_select_feature": model_args.mm_vision_select_feature,
                    "mm_use_im_start_end": model_args.mm_use_im_start_end,
                    "mm_use_im_patch_token": model_args.mm_use_im_patch_token,
                    "torch_dtype": "bfloat16" if args.bf16 else "float16" if args.fp16 else "float32",
                    "missing_image_policy": "native_zero_pixels",
                    "image_aspect_ratio": data_args.image_aspect_ratio}
        previous = read_ours_checkpoint(ours.ours_bank_in) if ours.ours_bank_in else None
        if previous:
            for key, value in metadata.items():
                if previous["model_metadata"].get(key) != value:
                    raise ValueError(f"previous stage model metadata mismatch: {key}")
        dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
        tokenizer, model, processor, _ = load_base_llava(metadata, device=device, dtype=dtype)
        model.config.use_cache = False
        model.config.mm_projector_lr = args.mm_projector_lr
        bank = attach_ours_llava(model)
        if previous:
            bank.load_bank_state_dict(previous["bank"], strict=True)
            router = RidgeRouter.from_state_dict(previous["router"], device=device)
            tasks = list(previous["tasks"])
            if router.memory_per_task != ours.ours_router_memory or router.seed != ours.ours_router_seed:
                raise ValueError("previous stage router memory/seed mismatch")
            provenance["previous_bank_sha256"] = file_sha256(ours.ours_bank_in)
            del previous
        else:
            router = RidgeRouter(5120, ours.ours_router_memory, ridge=1.0,
                                 modality_slices=MODALITY_SLICES, seed=ours.ours_router_seed)
            tasks = []
        if ours.ours_task_name in tasks:
            raise ValueError("task already has an expert in the input bank")
        old_experts = _expert_digests(bank)
        task_index = bank.add_expert()
        initial_new_expert = _expert_digests(bank)[-1]
        if args.gradient_checkpointing:
            enable_frozen_gradient_checkpointing(model)
        data_args.image_processor = processor
        data_args.is_multimodal = True
        data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        data_module = native.make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
        native_dataset = data_module["train_dataset"]
        if not len(native_dataset):
            raise ValueError("empty task training JSON")
        native_collator = data_module["data_collator"]

        class IndexedDataset(torch.utils.data.Dataset):
            def __len__(self):
                return len(native_dataset)

            def __getitem__(self, index):
                item = native_dataset[index]
                item["_ours_index"] = index
                return item

            @property
            def lengths(self):
                return native_dataset.lengths

            @property
            def modality_lengths(self):
                return native_dataset.modality_lengths

        def collate(items):
            indices = torch.tensor([item.pop("_ours_index") for item in items], dtype=torch.long)
            batch = native_collator(items)
            batch["_ours_indices"] = indices
            return batch

        class OursTrainer(_NativeWarmupSchedulerMixin, native.LLaVATrainer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.coverage = Counter()
                self.step_seconds = 0.0
                self.microsteps = 0
                self.loss_min = float("inf")
                self.loss_max = float("-inf")

            def compute_loss(self, model, inputs, return_outputs=False):
                indices = inputs.pop("_ours_indices")
                self.coverage.update(indices.detach().cpu().tolist())
                if self.model.training or self.model.get_model().training:
                    raise RuntimeError("frozen backbone unexpectedly entered train mode")
                result = super().compute_loss(model, inputs, return_outputs=return_outputs)
                loss = result[0] if return_outputs else result
                value = loss.detach().float().item()
                if not torch.isfinite(loss.detach()).all().item():
                    raise FloatingPointError(f"non-finite native loss at step {self.state.global_step}")
                self.loss_min = min(self.loss_min, value)
                self.loss_max = max(self.loss_max, value)
                return result

            def training_step(self, model, inputs):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                begin = time.perf_counter()
                loss = super().training_step(model, inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                self.step_seconds += time.perf_counter() - begin
                self.microsteps += 1
                return loss

            def _save(self, output_dir=None, state_dict=None):
                # HF's checkpoint machinery still saves optimizer/scheduler/RNG
                # and TrainerState. Never call PreTrainedModel.save_pretrained.
                destination = Path(output_dir or self.args.output_dir)
                destination.mkdir(parents=True, exist_ok=True)
                self.model.config.save_pretrained(destination)
                self.tokenizer.save_pretrained(destination)
                _atomic_save(destination / "training_args.bin", self.args, tensor=True)
                _atomic_save(destination / "expert_bank_training.pth",
                             {"bank": _cpu_state(bank.bank_state_dict()),
                              "task": ours.ours_task_name, "global_step": self.state.global_step,
                              "model_metadata": metadata, "complete": False}, tensor=True)

        data_module["train_dataset"] = IndexedDataset()
        data_module["data_collator"] = collate
        trainer = OursTrainer(model=model, tokenizer=tokenizer, args=args, **data_module)
        trainable = sum(parameter.numel() for parameter in bank.trainable_parameters())
        if trainable != bank.expert_parameter_count(task_index):
            raise RuntimeError("parameters outside the newest expert are trainable")
        if rank == 0:
            provenance["source_sha256"] = _source_hashes(native, file_sha256)
            provenance["model_sha256"] = _hash_assets(metadata, file_sha256)
            provenance["training_json_sha256"] = file_sha256(data_args.data_path)
        train_result = trainer.train()
        trainer.save_state()
        if trainer.state.global_step < 1 or trainer.microsteps < 1:
            raise RuntimeError("training completed without an optimizer step")
        after = _expert_digests(bank)
        if after[:-1] != old_experts or after[-1] == initial_new_expert:
            raise RuntimeError("old expert changed or new expert did not update")
        if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
            raise RuntimeError("a frozen base/projector/old-expert parameter received gradients")
        local_stats = {"rank": rank, "coverage": dict(trainer.coverage),
                       "microsteps": trainer.microsteps, "step_seconds": trainer.step_seconds,
                       "loss_min": trainer.loss_min, "loss_max": trainer.loss_max,
                       "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       "peak_allocated": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                       "peak_reserved": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0}
        gathered = [None] * world_size
        if distributed:
            dist.all_gather_object(gathered, local_stats)
        else:
            gathered[0] = local_stats
        # Only rank zero extracts exemplars and fits/saves the router. Broadcast
        # errors as well as success so other ranks never hang at a success barrier.
        final_error = [None]
        if rank == 0:
            try:
                features, selected, candidate_count = _router_exemplars(
                    native_dataset, processor, model, bank, tokenizer,
                    ours.ours_router_memory, ours.ours_router_seed + task_index)
                router.observe(features, task_index, seed=ours.ours_router_seed + task_index)
                memory_order = torch.randperm(
                    len(selected), generator=torch.Generator().manual_seed(ours.ours_router_seed + task_index))
                selected = [selected[index] for index in memory_order.tolist()]
                router.fit(bank.num_experts, device=device)
                tasks.append(ours.ours_task_name)
                metadata["asset_sha256"] = provenance["model_sha256"]
                payload = {"format_version": 1, "bank": _cpu_state(bank.bank_state_dict()),
                           "router": router.state_dict(), "tasks": tasks,
                           "projector_sha256": model._ours_projector_sha256,
                           "model_metadata": metadata}
                coverage = Counter()
                for item in gathered:
                    coverage.update(item.pop("coverage"))
                provenance.update({"global_step": trainer.state.global_step,
                                   "train_metrics": train_result.metrics,
                                   "optimizer_class": type(trainer.optimizer).__module__ + "." + type(trainer.optimizer).__qualname__,
                                   "scheduler_class": type(trainer.lr_scheduler).__module__ + "." + type(trainer.lr_scheduler).__qualname__,
                                   "scheduler_policy": "native_deepspeed_warmup_lr",
                                   "requested_scheduler": args.lr_scheduler_type.value,
                                   "scheduler_warmup_num_steps": trainer.lr_scheduler.warmup_num_steps,
                                   "scheduler_warmup_type": trainer.lr_scheduler.warmup_type,
                                   "scheduler_min_lrs": trainer.lr_scheduler.min_lrs,
                                   "scheduler_max_lrs": trainer.lr_scheduler.max_lrs,
                                   "trainable_parameters": trainable,
                                   "stored_expert_parameters": sum(bank.expert_parameter_count(i) for i in range(bank.num_experts)),
                                   "router_memory_bytes": router.memory_bytes(),
                                   "router_coefficient_bytes": sum(t.numel() * t.element_size()
                                                                   for t in (router.weight, router.center, router.prior)),
                                   "router_candidates": candidate_count, "router_exemplars": selected,
                                   "training_rows": len(native_dataset), "seen_training_rows": len(coverage),
                                   "training_sample_visits": sum(coverage.values()),
                                   "sample_coverage": dict(coverage), "per_rank": gathered,
                                   "mean_train_microstep_seconds": sum(item["step_seconds"] for item in gathered)
                                   / sum(item["microsteps"] for item in gathered),
                                   "expert_sha256_before": old_experts,
                                   "expert_sha256_after": after, "projector_sha256": model._ours_projector_sha256,
                                   "tasks": tasks, "model_metadata": metadata})
                model.config.save_pretrained(output)
                tokenizer.save_pretrained(output)
                _atomic_save(final_path, payload, tensor=True)
                published = True
                provenance.update({"bank_sha256": file_sha256(final_path), "ok": True,
                                   "wall_seconds": time.time() - started,
                                   "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
                _atomic_save(output / "provenance.json", provenance)
            except Exception as error:
                final_error[0] = f"{type(error).__name__}: {error}"
        if distributed:
            dist.broadcast_object_list(final_error, src=0)
        if final_error[0] is not None:
            raise RuntimeError("rank-zero router/checkpoint finalization failed: " + final_error[0])
        if distributed:
            dist.barrier()
    except Exception as error:
        if rank == 0:
            if published and final_path.exists():
                final_path.unlink()
            provenance.update({"ok": False, "error": f"{type(error).__name__}: {error}",
                               "wall_seconds": time.time() - started})
            _atomic_save(output / "provenance.json", provenance)
        raise


def main():
    # Match train_mem.py: patch attention before importing Transformers/native train.
    # Argument help needs neither a GPU nor FlashAttention's CUDA extension.
    import torch
    if not any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        if "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        from llava.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        replace_llama_attn_with_flash_attn()
    import transformers
    from llava.train import train as native
    try:
        _run(native, torch, transformers)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
