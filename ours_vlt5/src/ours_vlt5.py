"""Protocol-A adapters; native model/scorer behavior is otherwise unchanged.

Visual experts copy only the native visual projection modules. The vocabulary
embedding used for object order remains the frozen, shared T5 embedding.
"""
import argparse
import copy
import re

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.t5.modeling_t5 import T5Stack

from ours_core.lora import ExpertBank
from ours_core.router import RidgeRouter

__all__ = ["parse_ours_args", "attach_ours", "router_features", "routed_test_step"]


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_ours_args(argv):
    """Remove only ours options before passing the remainder to native parsing."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ours_mode", choices=("expand", "no_expansion"), default="expand")
    parser.add_argument("--ours_router_memory", type=_positive_int, required=True)
    parser.add_argument("--ours_eval_split", choices=("test", "val", "both"), default="both")
    parser.add_argument("--ours_task_order", choices=("native", "reverse"), default="native")
    parser.add_argument("--ours_rank", type=_positive_int, default=8)
    parser.add_argument("--ours_alpha", type=float, default=16)
    parser.add_argument("--ours_decoder_cross_o", action="store_true",
                        help="Warm Q/V and decoder cross-attention output LoRA (v1)")
    return parser.parse_known_args(argv)


class _VisualEmbeddingDispatch(nn.Module):
    """Run the native VisualEmbedding implementation with bank-owned components.

    A shallow, nonregistered view avoids mutating the live module while keeping
    its object-order embedding shared. Uniform mode averages complete visual
    embeddings, including each expert's own normalization.
    """
    def __init__(self, base, bank, names):
        super().__init__()
        self.base = base
        self.bank = bank
        self.names = tuple(names)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base"), name)

    def _expert_forward(self, expert, *args, **kwargs):
        view = copy.copy(self.base)
        view._modules = self.base._modules.copy()
        for name in self.names:
            view._modules[name] = self.bank.modules[name][expert]
        return view(*args, **kwargs)

    def forward(self, *args, **kwargs):
        if self.bank.mode == "off":
            return self.base(*args, **kwargs)
        if self.bank.mode == "single":
            return self._expert_forward(self.bank.active, *args, **kwargs)
        if self.bank.mode == "uniform":
            result = self._expert_forward(0, *args, **kwargs)
            for expert in range(1, self.bank.num_experts):
                result = result + self._expert_forward(expert, *args, **kwargs)
            return result / self.bank.num_experts
        raise RuntimeError("invalid visual expert mode")


def attach_ours(model, rank=8, alpha=16, *, allow_tiny=False, decoder_cross_o=False):
    """Attach q/v and optionally only decoder cross-attention output projections.

    ``allow_tiny`` is an explicit CPU-checker escape hatch, never inferred from
    the model. It checks the exact target set against both configured depths.
    """
    encoder_depth = int(model.config.num_layers)
    decoder_depth = int(model.config.num_decoder_layers or encoder_depth)
    if not allow_tiny and (encoder_depth != 12 or decoder_depth != 12 or model.config.d_model != 768):
        raise RuntimeError("production VL-T5 requires 12 encoder/decoder layers and d_model=768")
    expected = set()
    for side, depth in (("encoder", encoder_depth), ("decoder", decoder_depth)):
        for index in range(depth):
            for projection in ("q", "v"):
                expected.add(f"{side}.block.{index}.layer.0.SelfAttention.{projection}")
                if side == "decoder":
                    expected.add(f"decoder.block.{index}.layer.1.EncDecAttention.{projection}")
    pattern = re.compile(r"(?:encoder|decoder)\.block\.\d+\.layer\.[01]\.(?:SelfAttention|EncDecAttention)\.[qv]")
    found = {name for name, module in model.named_modules()
             if pattern.fullmatch(name) and isinstance(module, nn.Linear)}
    if found != expected or (not allow_tiny and len(found) != 72):
        raise RuntimeError(f"VL-T5 LoRA targets differ: expected {len(expected)}, found {len(found)}; "
                           f"missing={sorted(expected - found)}, extra={sorted(found - expected)}")
    outputs = {f"decoder.block.{i}.layer.1.EncDecAttention.o": i for i in range(decoder_depth)} if decoder_cross_o else {}
    for name in outputs:
        if not isinstance(model.get_submodule(name), nn.Linear):
            raise RuntimeError("Missing decoder cross-attention output linear: " + name)
    expected.update(outputs)
    visual = model.encoder.visual_embedding
    names = [name for name in ("feat_embedding", "absolute_vis_pos_embedding", "img_order_embedding", "layer_norm")
             if hasattr(visual, name)]
    if not {"feat_embedding", "absolute_vis_pos_embedding"}.issubset(names):
        raise RuntimeError("native VL-T5 visual embedding components are missing")
    if hasattr(visual, "obj_order_embedding") and visual.obj_order_embedding is not model.shared:
        raise RuntimeError("native object-order embedding must reference T5 shared embedding")
    model.requires_grad_(False)
    bank = ExpertBank()
    bank.attach(model, lambda name, module: name in expected, rank=rank, alpha=alpha)
    for name, index in outputs.items():
        # Independent A draws leave the original Q/V and loader RNG streams untouched.
        bank.projections[name].init_stream = index + 1
    for name in names:
        def factory(index, name=name):
            source = getattr(visual, name) if index == 0 else bank.modules[name][index - 1]
            return copy.deepcopy(source)
        bank.register_module_bank(name, factory)
    model.encoder.visual_embedding = _VisualEmbeddingDispatch(visual, bank, names)
    # Native JointEncoder bypasses T5Stack.__init__, but its text-only forward
    # still needs the stack's checkpointing flag in transformers 4.30.
    if not hasattr(model.encoder, "gradient_checkpointing"):
        model.encoder.gradient_checkpointing = False
    model.eval()
    return bank


def _restore_selection(bank, mode, active):
    if mode == "uniform":
        bank.set_uniform()
    else:
        bank.set_active(active if mode == "single" else None)


@torch.no_grad()
def router_features(model, bank, batch):
    """Frozen normalized image/text means; production shape is [B, 2816]."""
    device = next(model.parameters()).device
    vis_feats = batch["vis_feats"].to(device=device, dtype=torch.float32)
    input_ids = batch["input_ids"].to(device=device)
    if vis_feats.ndim != 3 or vis_feats.shape[-1] != 2048 or len(vis_feats) != len(input_ids):
        raise ValueError("VL-T5 routing requires aligned [B,N,2048] visual features")
    mask = input_ids.ne(model.config.pad_token_id)
    if not mask.any(dim=1).all():
        raise ValueError("router questions cannot consist entirely of padding")
    mode, active = bank.mode, bank.active
    model.eval()
    bank.set_active(None)
    try:
        # Bypass JointEncoder.forward: no visual tokens or task expert can leak
        # into the frozen question representation.
        hidden = T5Stack.forward(model.encoder, input_ids=input_ids,
                                 attention_mask=mask, use_cache=False,
                                 return_dict=True).last_hidden_state.float()
        question = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return torch.cat((F.normalize(vis_feats.mean(1), dim=-1),
                          F.normalize(question, dim=-1)), dim=-1).float()
    finally:
        _restore_selection(bank, mode, active)


def _slice_batch(batch, indices, size):
    selected = indices.tolist()
    result = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim and len(value) == size:
            result[key] = value.index_select(0, indices.to(value.device))
        elif isinstance(value, (list, tuple)) and len(value) == size:
            items = [value[index] for index in selected]
            result[key] = tuple(items) if isinstance(value, tuple) else items
        else:
            result[key] = value
    return result


def _modality_router(router, modality, device):
    if router.modality == modality:
        return router
    # A fit replaces weight, so this cache invalidates on observe/refit without
    # copying thousands of exemplars or solving ridge on every evaluation batch.
    cache = getattr(router, "_ours_modality_cache", None)
    if cache is None or cache[0] is not router.weight:
        cache = (router.weight, {})
        router._ours_modality_cache = cache
    if modality not in cache[1]:
        selected = RidgeRouter(router.feature_dim, router.memory_per_task,
                               ridge=router.ridge, modality=modality,
                               modality_slices=router.modality_slices, seed=router.seed)
        selected.memory = router.memory
        selected.fit(router.num_experts, device, per_task_limit=router.per_task_limit)
        cache[1][modality] = selected
    return cache[1][modality]


@torch.no_grad()
def routed_test_step(model, bank, router, batch, oracle_task=None, variant="native", *, seed=17, **generation_kwargs):
    """Generate grouped by predicted expert, restoring the original batch order.

    Returns native ``pred_ans``/``token_ids`` plus CPU ``expert_ids``. Uniform
    selection is encoded as -1. A supplied seed determines random routing; the
    caller should vary it by batch when evaluating an entire dataset.
    """
    if variant not in {"native", "oracle", "image", "question", "random", "uniform"}:
        raise ValueError(f"unknown routing variant: {variant}")
    if not bank.num_experts:
        raise ValueError("routing requires at least one expert")
    size = len(batch["input_ids"])
    model.eval()
    mode, active = bank.mode, bank.active
    try:
        if variant == "uniform":
            bank.set_uniform()
            result = model.test_step(batch, **generation_kwargs)
            result["expert_ids"] = torch.full((size,), -1, dtype=torch.long)
            return result
        if variant == "oracle":
            if oracle_task is None:
                raise ValueError("oracle routing requires oracle_task")
            experts = torch.as_tensor(oracle_task, dtype=torch.long, device="cpu")
            experts = experts.expand(size) if experts.ndim == 0 else experts
        elif variant == "random":
            experts = torch.randint(bank.num_experts, (size,), generator=torch.Generator().manual_seed(seed))
        else:
            features = router_features(model, bank, batch)
            selected_router = _modality_router(router, variant, features.device) if variant in {"image", "question"} else router
            experts = selected_router.predict(features).detach().cpu()
        if experts.shape != (size,) or ((experts < 0) | (experts >= bank.num_experts)).any():
            raise ValueError("router selected an invalid expert")
        answers = [None] * size
        token_rows = [None] * size
        for expert in experts.unique(sorted=True).tolist():
            indices = torch.nonzero(experts == expert, as_tuple=False).flatten()
            bank.set_active(expert)
            output = model.test_step(_slice_batch(batch, indices, size), **generation_kwargs)
            if len(output["pred_ans"]) != len(indices):
                raise RuntimeError("native generation returned the wrong answer count")
            for offset, index in enumerate(indices.tolist()):
                answers[index] = output["pred_ans"][offset]
                if "token_ids" in output:
                    token_rows[index] = output["token_ids"][offset]
        result = {"pred_ans": answers, "expert_ids": experts}
        if size and all(row is not None for row in token_rows):
            result["token_ids"] = nn.utils.rnn.pad_sequence(token_rows, batch_first=True,
                                                           padding_value=model.config.pad_token_id)
        return result
    finally:
        _restore_selection(bank, mode, active)
