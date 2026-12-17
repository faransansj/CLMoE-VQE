"""Frozen Vicuna/CLIP initialization, expandable q/v LoRA, and shared routing."""
import hashlib
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ours_core.lora import ExpertBank
from ours_core.router import RidgeRouter


MODALITY_SLICES = {"image": (0, 1024), "question": (1024, 5120)}
CHECKPOINT_KEYS = {"format_version", "bank", "router", "tasks",
                   "projector_sha256", "model_metadata"}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_train(self, mode=True):
    # Trainer calls train() before every step. Autograd is independent of mode.
    return nn.Module.train(self, False)


def _encode_images(self, images):
    # Native CLIP casts its output back to input pixel dtype; official evaluation
    # sends fp16 pixels even for a checkpoint whose frozen projector is bf16.
    tower = self.get_vision_tower()
    if isinstance(images, list):
        images = [image.to(device=tower.device, dtype=tower.dtype) for image in images]
    else:
        images = images.to(device=tower.device, dtype=tower.dtype)
    return self.get_model().mm_projector(tower(images))


def attach_ours_llava(model, rank=8, alpha=16):
    """Attach exactly the 64 Vicuna attention q/v projections, before DDP."""
    expected = {f"model.layers.{layer}.self_attn.{projection}"
                for layer in range(32) for projection in ("q_proj", "v_proj")}
    actual = {name for name, module in model.named_modules()
              if name in expected and isinstance(module, nn.Linear)}
    if actual != expected or len(model.model.layers) != 32:
        raise RuntimeError("ours LLaVA requires exactly 32 layers and 64 q/v Linear targets")
    bank = ExpertBank()
    bank.attach(model, lambda name, module: name in expected, rank=rank, alpha=alpha)
    model.train = MethodType(_frozen_train, model)
    model.eval()
    return bank


def enable_frozen_gradient_checkpointing(model):
    """Checkpoint decoder blocks without switching the frozen backbone to train.

    LlamaModel's native checkpoint branch requires self.training. Non-reentrant
    checkpointing here instead keys on autograd, and supports frozen embedding
    inputs (no synthetic input gradients needed). No parameter names change.
    """
    for layer in model.model.layers:
        if getattr(layer, "_ours_checkpointed", False):
            continue
        original_forward = layer.forward

        def make_forward(original):
            def forward(self, *args, **kwargs):
                if torch.is_grad_enabled():
                    if kwargs.get("use_cache", False):
                        raise ValueError("decoder checkpointing cannot use KV caching")
                    return checkpoint(original, *args, use_reentrant=False, **kwargs)
                return original(*args, **kwargs)
            return forward

        layer.forward = MethodType(make_forward(original_forward), layer)
        layer._ours_checkpointed = True
    model.config.use_cache = False


@torch.no_grad()
def router_features(model, bank, tokenizer, image_tensor, human_text):
    """Raw human turn and image -> float32 [5120]; None uses native zero pixels."""
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    if not isinstance(human_text, str):
        raise TypeError("router human_text must be a raw human string")
    if image_tensor is None:
        crop = model.get_vision_tower().image_processor.crop_size
        image_tensor = torch.zeros(3, crop["height"], crop["width"])
    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError("router requires one native-preprocessed image tensor")
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1 or image_tensor.shape[1] != 3:
        raise ValueError("router requires a single RGB image [1,3,H,W]")
    model.eval()
    mode, active = bank.mode, bank.active
    try:
        bank.set_active(None)
        tower = model.get_vision_tower()
        if tower.select_layer != -2 or tower.select_feature != "patch":
            raise ValueError("router requires CLIP layer -2 patch features")
        patches = tower(image_tensor.to(device=tower.device, dtype=tower.dtype))
        if patches.ndim != 3 or patches.shape[0] != 1 or patches.shape[-1] != 1024:
            raise ValueError("router requires 1024-dimensional CLIP patch features")
        image = F.normalize(patches.float().mean(dim=1), dim=-1)
        text = human_text
        for marker in ("<image>", "<im_start>", "<im_end>", "<Image>", "</Image>"):
            text = text.replace(marker, "")
        conversation = conv_templates["vicuna_v1"].copy()
        conversation.append_message(conversation.roles[0], text.strip())
        conversation.append_message(conversation.roles[1], None)
        ids = tokenizer_image_token(conversation.get_prompt(), tokenizer,
                                    IMAGE_TOKEN_INDEX, return_tensors="pt")
        ids = ids[ids != IMAGE_TOKEN_INDEX]
        if ids.numel() == 0:
            raise ValueError("router prompt tokenized to an empty sequence")
        device = model.get_input_embeddings().weight.device
        ids = ids.unsqueeze(0).to(device)
        # Calling the decoder directly avoids both the multimodal path and logits.
        hidden = model.get_model()(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   use_cache=False, return_dict=True).last_hidden_state
        if hidden.ndim != 3 or hidden.shape[-1] != 4096:
            raise ValueError("router requires 4096-dimensional Vicuna hidden states")
        question = F.normalize(hidden.float().mean(dim=1), dim=-1)
        features = torch.cat((image.to(device), question), dim=-1).squeeze(0)
        if features.shape != (5120,) or not torch.isfinite(features).all():
            raise ValueError("invalid LLaVA router features")
        return features
    finally:
        if mode == "uniform":
            bank.set_uniform()
        else:
            bank.set_active(active)


def _validate_metadata(metadata):
    required = {"model_name_or_path", "vision_tower", "pretrain_mm_mlp_adapter",
                "version", "model_max_length", "padding_side", "mm_projector_type",
                "mm_vision_select_layer", "mm_vision_select_feature",
                "mm_use_im_start_end", "mm_use_im_patch_token", "image_aspect_ratio",
                "missing_image_policy", "torch_dtype"}
    if not isinstance(metadata, dict) or not required <= metadata.keys():
        raise ValueError("incomplete reproducible LLaVA model_metadata")
    if metadata["missing_image_policy"] != "native_zero_pixels":
        raise ValueError("incompatible router missing-image policy")
    if (metadata["mm_vision_select_layer"] != -2
            or metadata["mm_vision_select_feature"] != "patch"
            or metadata["image_aspect_ratio"] != "pad"
            or metadata["padding_side"] != "right"
            or metadata["version"] not in ("v1", "vicuna_v1")):
        raise ValueError("ours requires Vicuna v1, right padding, image pad, CLIP patch layer -2")
    for key in ("model_name_or_path", "vision_tower"):
        if not Path(metadata[key]).is_dir():
            raise FileNotFoundError(f"{key} must name an immutable local model directory: {metadata[key]}")
    if not Path(metadata["pretrain_mm_mlp_adapter"]).is_file():
        raise FileNotFoundError(metadata["pretrain_mm_mlp_adapter"])


def load_base_llava(model_metadata, *, device="cuda", dtype=None):
    """Initialize native LLaVA from local Vicuna, CLIP and a strict projector."""
    _validate_metadata(model_metadata)
    from transformers import AutoTokenizer
    from llava import conversation as conversation_lib
    from llava.model import LlavaLlamaForCausalLM

    metadata = dict(model_metadata)
    if dtype is None:
        precision = metadata["torch_dtype"]
        if precision not in ("float16", "bfloat16", "float32"):
            raise ValueError("unsupported frozen backbone precision")
        dtype = getattr(torch, precision)
    model = LlavaLlamaForCausalLM.from_pretrained(
        metadata["model_name_or_path"], torch_dtype=dtype, low_cpu_mem_usage=True)
    if model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32:
        raise ValueError("production ours LLaVA requires 32-layer 4096-wide Vicuna")
    tokenizer = AutoTokenizer.from_pretrained(
        metadata["model_name_or_path"], model_max_length=metadata["model_max_length"],
        padding_side=metadata["padding_side"], use_fast=True)
    tokenizer.pad_token = tokenizer.unk_token
    conversation_lib.default_conversation = conversation_lib.conv_templates[metadata["version"]]
    arguments = SimpleNamespace(**metadata, tune_mm_mlp_adapter=False)
    # Native initialization uses strict=False. Load the fixed projector ourselves.
    vision_arguments = SimpleNamespace(**vars(arguments))
    vision_arguments.pretrain_mm_mlp_adapter = None
    model.get_model().initialize_vision_modules(vision_arguments, fsdp=[])
    state = torch.load(metadata["pretrain_mm_mlp_adapter"], map_location="cpu")
    projector = {key.split("mm_projector.", 1)[1]: value for key, value in state.items()
                 if "mm_projector." in key}
    model.get_model().mm_projector.load_state_dict(projector, strict=True)
    old_vocab_size = len(tokenizer)
    model.initialize_vision_tokenizer(arguments, tokenizer=tokenizer)
    # Patch-token resize is random in native code. Frozen extra rows must instead
    # be deterministic across processes; start/end rows retain native projector init.
    if metadata["mm_use_im_patch_token"] and len(tokenizer) > old_vocab_size:
        from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN
        token_id = tokenizer.convert_tokens_to_ids(DEFAULT_IMAGE_PATCH_TOKEN)
        if token_id >= old_vocab_size:
            with torch.no_grad():
                for embedding in (model.get_input_embeddings(), model.get_output_embeddings()):
                    embedding.weight[token_id].copy_(embedding.weight[:old_vocab_size].mean(dim=0))
    model.config.image_aspect_ratio = metadata["image_aspect_ratio"]
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.config.mm_use_im_start_end = metadata["mm_use_im_start_end"]
    model.config.mm_use_im_patch_token = metadata["mm_use_im_patch_token"]
    model.config.tune_mm_mlp_adapter = False
    model.config.freeze_mm_mlp_adapter = True
    model.to(device=device, dtype=dtype)
    model.encode_images = MethodType(_encode_images, model)
    model.requires_grad_(False)
    model.eval()
    model._ours_model_metadata = metadata
    model._ours_projector_sha256 = file_sha256(metadata["pretrain_mm_mlp_adapter"])
    tower = model.get_vision_tower()
    if tower.hidden_size != 1024:
        raise ValueError("production ours LLaVA requires a 1024-wide CLIP tower")
    context_len = getattr(model.config, "max_sequence_length", 2048)
    return tokenizer, model, tower.image_processor, context_len


def read_ours_checkpoint(path):
    """Validate the portable bank envelope before allocating a base model."""
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or set(state) != CHECKPOINT_KEYS or state["format_version"] != 1:
        raise ValueError("invalid ours LLaVA checkpoint schema/version")
    _validate_metadata(state["model_metadata"])
    tasks = state["tasks"]
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or not task for task in tasks)
            or len(set(tasks)) != len(tasks) or state["bank"]["num_experts"] != len(tasks)):
        raise ValueError("checkpoint task list and expert count disagree")
    actual_sha = file_sha256(state["model_metadata"]["pretrain_mm_mlp_adapter"])
    if state["projector_sha256"] != actual_sha:
        raise ValueError("fixed projector SHA-256 mismatch")
    asset_hashes = state["model_metadata"].get("asset_sha256")
    if not isinstance(asset_hashes, dict) or not asset_hashes:
        raise ValueError("checkpoint lacks frozen model asset SHA-256 attestations")
    for asset, expected_sha in asset_hashes.items():
        if file_sha256(asset) != expected_sha:
            raise ValueError(f"frozen model asset SHA-256 mismatch: {asset}")
    for name, projection in state["bank"]["projections"].items():
        for key, tensor in projection["state"].items():
            if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid expert tensor: {name}.{key}")
    router_state = state["router"]
    expected_router_keys = {"feature_dim", "memory_per_task", "ridge", "modality",
                            "modality_slices", "seed", "memory", "num_experts", "per_task_limit"}
    if (set(router_state) != expected_router_keys or router_state["feature_dim"] != 5120
            or router_state["modality_slices"] != MODALITY_SLICES
            or router_state["num_experts"] != len(tasks) or router_state["ridge"] != 1.0
            or router_state["modality"] != "joint" or router_state["per_task_limit"] is not None
            or [task for _, task in router_state["memory"]] != list(range(len(tasks)))):
        raise ValueError("checkpoint router configuration/tasks disagree with ours protocol")
    return state


def load_ours_checkpoint(path, *, device="cuda", dtype=None):
    state = read_ours_checkpoint(path)
    tokenizer, model, processor, context_len = load_base_llava(
        state["model_metadata"], device=device, dtype=dtype)
    bank = attach_ours_llava(model)
    bank.load_bank_state_dict(state["bank"], strict=True)
    model.requires_grad_(False)
    router = RidgeRouter.from_state_dict(state["router"], device=device)
    model.config.use_cache = True
    return tokenizer, model, processor, context_len, bank, router, list(state["tasks"])
