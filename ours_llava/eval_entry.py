"""Run an upstream B/C generator unchanged with a strictly reloaded ours bank.

Each native answers file gains ``.routing.json`` and ``.provenance.json``
sidecars. Question coverage is ordered (including duplicate question IDs).
Only the original JSON human text reaches the router: generated reasoning,
native answer instructions, ``ins_type``, and dataset labels never do.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import runpy
import sys
import time

import torch

from ours_core.router import RidgeRouter
from ours_llava.model import load_ours_checkpoint, router_features


_GENERATORS = {
    "llava.eval.CLMoE.model_vqa_cc_instruction",
    "llava.eval.SMoLoRA.MET.model_vqa_cc_instruction",
    "llava.eval.SMoLoRA.MET.model_vqa_science",
    "llava.eval.SMoLoRA.MET.model_text_vqa",
    "llava.eval.SMoLoRA.MET.model_caption",
    "llava.eval.SMoLoRA.MET.model_gqa",
    "llava.eval.SMoLoRA.MET.model_vizwiz",
    "llava.eval.SMoLoRA.MET.model_ocr_vqa",
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset_hashes(metadata):
    assets = {}
    for key in ("model_name_or_path", "vision_tower", "pretrain_mm_mlp_adapter"):
        root = Path(metadata[key]).expanduser().resolve(strict=True)
        files = sorted(path for path in root.rglob("*") if path.is_file()) if root.is_dir() else [root]
        if not files:
            raise ValueError(f"No model asset files at {root}")
        assets[key] = {
            "path": str(root),
            "files": {
                str(path.relative_to(root)) if root.is_dir() else path.name: {
                    "sha256": _sha256(path), "bytes": path.stat().st_size,
                }
                for path in files
            },
        }
    return assets


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


class _Questions(list):
    """Preserve native chunk slicing while observing the selected iteration."""

    def __init__(self, rows, indices, run):
        super().__init__(rows)
        self.indices = indices
        self.run = run

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(key, slice):
            return _Questions(result, self.indices[key], self.run)
        return result

    def __iter__(self):
        for index, row in zip(self.indices, super().__iter__()):
            self.run.begin_question(index, row)
            yield row


class _Evaluation:
    def __init__(self, options, native_argv):
        self.options = options
        self.native_argv = native_argv
        self.started = time.perf_counter()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.native_args = None
        self.current = None
        self.expected_ids = None
        self.expected_indices = None
        self.records = []
        self.loaded = False
        self.device = None
        self.cuda_visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.random = torch.Generator(device="cpu").manual_seed(options.ours_random_seed)
        self.provenance = {
            "format_version": 1,
            "generator": options.generator,
            "argv": list(sys.argv),
            "native_argv": list(native_argv),
            "variant": options.variant,
            "oracle_task_index": options.oracle_task_index,
            "random_seed": options.ours_random_seed,
            "started_at": self.started_at,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "environment": sorted(
                f"{dist.metadata['Name']}=={dist.version}"
                for dist in importlib.metadata.distributions()
                if dist.metadata.get("Name")
            ),
            "cuda_visible_devices": self.cuda_visibility,
        }

    def capture_args(self, args):
        if not hasattr(args, "question_file") or not hasattr(args, "answers_file"):
            return
        if self.native_args is not None:
            raise RuntimeError("Native generator parsed its arguments more than once")
        self.native_args = args
        self.provenance["native_arguments"] = vars(args).copy()

    def capture_questions(self, handle, value):
        if self.native_args is None or not hasattr(handle, "name"):
            return value
        expected_path = Path(self.native_args.question_file).expanduser().resolve()
        if not isinstance(handle.name, (str, bytes, os.PathLike)):
            return value
        if Path(os.fsdecode(handle.name)).resolve() != expected_path:
            return value
        if self.expected_ids is not None:
            raise RuntimeError("Native generator loaded its question file more than once")
        if not isinstance(value, list) or not value:
            raise ValueError("Native question file must be a nonempty JSON list")
        chunks, index = self.native_args.num_chunks, self.native_args.chunk_idx
        if chunks < 1 or index < 0:
            raise ValueError("num-chunks must be positive and chunk-idx nonnegative")
        chunk_size = math.ceil(len(value) / chunks)
        start, stop = index * chunk_size, min((index + 1) * chunk_size, len(value))
        if start >= len(value):
            raise ValueError("chunk-idx selects no questions under the native chunking rule")
        selected = value[start:stop]
        for row in selected:
            if not isinstance(row, dict) or "question_id" not in row or not isinstance(row.get("text"), str):
                raise ValueError("Routing requires original question_id and human text fields")
            if "image" in row:
                if not isinstance(row["image"], str) or not row["image"]:
                    raise ValueError(f"Question {row['question_id']!r} has an invalid image path")
            elif self.options.generator != "llava.eval.SMoLoRA.MET.model_vqa_science":
                raise ValueError("This native generator requires an image for every question")
        self.expected_ids = [row["question_id"] for row in selected]
        self.expected_indices = list(range(start, stop))
        self.provenance["question_file"] = {
            "path": str(expected_path), "sha256": _sha256(expected_path),
            "total_questions": len(value), "selected_questions": len(selected),
        }
        return _Questions(value, list(range(len(value))), self)

    def begin_question(self, index, row):
        if self.current is not None and not self.records[-1]["generation_calls"]:
            raise RuntimeError("Native question advanced without a generation call")
        self.current = row
        self.records.append({
            "question_id": row["question_id"], "source_index": index,
            "image": row.get("image"), "expert": None, "generation_calls": 0,
            "routing_seconds": 0.0, "generation_seconds": 0.0,
        })

    def load_model(self, *args, **kwargs):
        if self.loaded:
            raise RuntimeError("This adapter supports one native model load per process")
        self.loaded = True
        if os.environ.get("CUDA_VISIBLE_DEVICES") != self.cuda_visibility:
            raise RuntimeError(
                "Native generator changed CUDA_VISIBLE_DEVICES; apply the approved "
                "execution patch removing GPU hardcodes before evaluation"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("Native B/C generators require CUDA (.cuda() is upstream behavior)")
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(self.device)
        checkpoint = Path(self.options.ours_bank).expanduser().resolve(strict=True)
        self.provenance["bank"] = {"path": str(checkpoint), "sha256": _sha256(checkpoint)}
        tokenizer, model, processor, context_len, bank, router, tasks = load_ours_checkpoint(
            checkpoint, device=self.device,
        )
        model.eval()
        model.requires_grad_(False)
        if self.options.variant == "oracle":
            if not 0 <= self.options.oracle_task_index < bank.num_experts:
                raise ValueError("oracle_task_index is outside the loaded bank")
        if self.options.variant in ("image", "question"):
            state = router.state_dict()
            state["modality"] = self.options.variant
            router = RidgeRouter.from_state_dict(state, device=self.device)
        elif router.modality != "joint":
            raise ValueError("Native evaluation requires the checkpoint's joint router")
        metadata = model._ours_model_metadata
        self.provenance.update({
            "model_metadata": metadata,
            "model_assets": _asset_hashes(metadata),
            "projector_sha256": model._ours_projector_sha256,
            "tasks": tasks,
            "dtype": str(next(model.parameters()).dtype),
            "router_modality": router.modality,
            "router_memory_bytes": router.memory_bytes(),
            "router_coefficient_bytes": sum(t.numel() * t.element_size()
                                             for t in (router.weight, router.center, router.prior)),
            "bank_parameters": sum(bank.expert_parameter_count(i) for i in range(bank.num_experts)),
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "gpu": {
                "name": torch.cuda.get_device_name(self.device),
                "total_memory": torch.cuda.get_device_properties(self.device).total_memory,
                "logical_device": self.device.index,
            },
        })
        self.num_experts = bank.num_experts
        original_generate = model.generate

        def generate(*generation_args, **generation_kwargs):
            if self.current is None:
                raise RuntimeError("generate called without an observed original human question")
            images = generation_kwargs.get("images")
            if images is None:
                if "image" in self.current:
                    raise ValueError("Native generator omitted a required question image")
                # Shared router_features(None) uses the approved native zero
                # pixels. Keep the native generate(images=None) call intact.
            elif not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] != 1:
                raise ValueError("Routing requires the actual preprocessed images tensor [1,3,H,W]")
            input_ids = generation_args[0] if generation_args else generation_kwargs.get("input_ids")
            if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
                raise ValueError("Native routing supports generation batch size one only")
            previous_mode, previous_active = bank.mode, bank.active
            record = self.records[-1]
            torch.cuda.synchronize(self.device)
            routing_start = time.perf_counter()
            try:
                variant = self.options.variant
                if variant == "uniform":
                    expert = None
                    bank.set_uniform()
                else:
                    if variant == "oracle":
                        expert = self.options.oracle_task_index
                    elif variant == "random":
                        expert = record["expert"]
                        if expert is None:
                            expert = int(torch.randint(bank.num_experts, (1,), generator=self.random).item())
                    else:
                        features = router_features(model, bank, tokenizer, images, self.current["text"])
                        expert = int(router.predict(features.unsqueeze(0)).item())
                    bank.set_active(expert)
                if record["generation_calls"] and record["expert"] != expert:
                    raise RuntimeError("Expert changed between generation calls for the same question")
                record["expert"] = expert
                torch.cuda.synchronize(self.device)
                generation_start = time.perf_counter()
                record["routing_seconds"] += generation_start - routing_start
                output = original_generate(*generation_args, **generation_kwargs)
                torch.cuda.synchronize(self.device)
                record["generation_seconds"] += time.perf_counter() - generation_start
                record["generation_calls"] += 1
                return output
            finally:
                if previous_mode == "uniform":
                    bank.set_uniform()
                else:
                    bank.set_active(previous_active if previous_mode == "single" else None)

        model.generate = generate
        self.model = model
        self.original_generate = original_generate
        return tokenizer, model, processor, context_len

    def finish(self, failure):
        if self.native_args is None:
            return
        answers = Path(self.native_args.answers_file).expanduser()
        emitted_ids = []
        coverage_error = None
        if failure is None:
            try:
                if not self.loaded or self.expected_ids is None:
                    raise RuntimeError("Native generator did not load the bank and original questions")
                with answers.open(encoding="utf-8") as handle:
                    emitted_ids = [json.loads(line)["question_id"] for line in handle if line.strip()]
                if [row["source_index"] for row in self.records] != self.expected_indices:
                    raise RuntimeError("Routed question indices differ from the native selected chunk")
                if emitted_ids != self.expected_ids or any(not row["generation_calls"] for row in self.records):
                    raise RuntimeError("Native answer coverage differs from routed question coverage")
            except Exception as error:
                coverage_error = error
                failure = error
        counts = Counter(str(row["expert"]) if row["expert"] is not None else "uniform"
                         for row in self.records if row["generation_calls"])
        if self.options.variant != "uniform" and hasattr(self, "num_experts"):
            for expert in range(self.num_experts):
                counts.setdefault(str(expert), 0)
        _write_json(str(answers) + ".routing.json", {
            "format_version": 1, "variant": self.options.variant,
            "ok": failure is None,
            "expected_question_ids": self.expected_ids,
            "emitted_question_ids": emitted_ids,
            "expert_counts": dict(counts), "questions": self.records,
        })
        routing_seconds = sum(row["routing_seconds"] for row in self.records)
        generation_seconds = sum(row["generation_seconds"] for row in self.records)
        completed = sum(bool(row["generation_calls"]) for row in self.records)
        self.provenance.update({
            "ok": failure is None,
            "error": None if failure is None else f"{type(failure).__name__}: {failure}",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.perf_counter() - self.started,
            "completed_questions": completed,
            "generation_calls": sum(row["generation_calls"] for row in self.records),
            "routing_seconds": routing_seconds,
            "generation_seconds": generation_seconds,
            "inference_ms_per_question": 1000 * (routing_seconds + generation_seconds) / completed if completed else None,
            "timing_scope": "CUDA-synchronized routing plus native generate; excludes preprocessing and decoding",
        })
        if self.device is not None:
            self.provenance["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            self.provenance["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        if answers.is_file():
            self.provenance["answers_sha256"] = _sha256(answers)
        _write_json(str(answers) + ".provenance.json", self.provenance)
        if coverage_error is not None:
            raise coverage_error


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--generator", required=True, choices=sorted(_GENERATORS))
    parser.add_argument("--ours_bank", required=True)
    parser.add_argument("--variant", choices=("native", "oracle", "image", "question", "random", "uniform"), default="native")
    parser.add_argument("--oracle_task_index", type=int)
    parser.add_argument("--ours_random_seed", type=int, default=42)
    options, native_argv = parser.parse_known_args(argv)
    if options.variant == "oracle" and options.oracle_task_index is None:
        parser.error("--variant oracle requires --oracle_task_index")
    if options.variant != "oracle" and options.oracle_task_index is not None:
        parser.error("--oracle_task_index is accepted only for --variant oracle")
    if native_argv[:1] == ["--"]:
        native_argv = native_argv[1:]
    run = _Evaluation(options, native_argv)
    spec = importlib.util.find_spec(options.generator)
    if spec is None or spec.origin is None:
        raise ImportError(f"Cannot locate native generator {options.generator}")
    run.provenance["source_sha256"] = {
        str(Path(path).resolve()): _sha256(path)
        for path in (spec.origin, __file__, importlib.import_module("ours_llava.model").__file__,
                     importlib.import_module("ours_core.lora").__file__,
                     importlib.import_module("ours_core.router").__file__)
    }
    builder = importlib.import_module("llava.model.builder")
    original_load = builder.load_pretrained_model
    original_parse = argparse.ArgumentParser.parse_args
    original_json_load = json.load
    original_argv = sys.argv

    def parse_args(native_parser, *args, **kwargs):
        namespace = original_parse(native_parser, *args, **kwargs)
        run.capture_args(namespace)
        return namespace

    def load_json(handle, *args, **kwargs):
        return run.capture_questions(handle, original_json_load(handle, *args, **kwargs))

    failure = None
    try:
        # Patch before runpy so direct ``from ... import load_pretrained_model``
        # bindings in the native generator receive the strict bank loader.
        builder.load_pretrained_model = run.load_model
        argparse.ArgumentParser.parse_args = parse_args
        json.load = load_json
        sys.argv = [spec.origin, *native_argv]
        runpy.run_module(options.generator, run_name="__main__", alter_sys=True)
    except BaseException as error:
        failure = error
        raise
    finally:
        sys.argv = original_argv
        json.load = original_json_load
        argparse.ArgumentParser.parse_args = original_parse
        builder.load_pretrained_model = original_load
        if hasattr(run, "model"):
            run.model.generate = run.original_generate
        run.finish(failure)


if __name__ == "__main__":
    main()
