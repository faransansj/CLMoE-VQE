"""Stage 0 VL-T5 attachment and question-level routing; native generation is unchanged."""
import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def embedding_router_features(model, batch):
    """Return [B, 2816]: normalized raw region mean, then non-pad embedding mean."""
    device = model.shared.weight.device
    ids = batch['input_ids'].to(device=device)
    visual = batch['vis_feats'].to(device=device, dtype=torch.float32)
    if (ids.ndim != 2 or visual.ndim != 3 or len(visual) != len(ids)
            or not visual.shape[1] or visual.shape[2] != 2048):
        raise ValueError('Expected aligned token IDs [B,L] and raw visual features [B,N,2048]')
    mask = ids.ne(model.config.pad_token_id)
    counts = mask.sum(1, keepdim=True)
    if not counts.all():
        raise ValueError('Router questions cannot consist entirely of padding')
    tokens = model.shared(ids).float()
    if tokens.shape[-1] != 768:
        raise ValueError('Expected 768-dimensional frozen shared embeddings')
    question = tokens.masked_fill_(~mask.unsqueeze(-1), 0).sum(1) / counts
    return torch.cat((F.normalize(visual.mean(1), dim=-1), F.normalize(question, dim=-1)), dim=-1)


def _native_dispatch():
    # The sealed VL-T5 runner adds src/ to sys.path; local callers import the package.
    if __package__:
        from .ours_vlt5 import _VisualEmbeddingDispatch, _slice_batch
    else:
        from ours_vlt5 import _VisualEmbeddingDispatch, _slice_batch
    return _VisualEmbeddingDispatch, _slice_batch


_TEMPORAL_TOKENS = 16
_TEMPORAL_WIDTH = 64


def temporal_parameters(width=768):
    """Extra trainable scalars per temporal expert, excluding the native visual path."""
    d = _TEMPORAL_WIDTH
    return 2 * width * d + 3 * d * d + _TEMPORAL_TOKENS * d


class _TemporalResidual(nn.Module):
    """Single-head attention over one video's ordered, projected motion tokens."""

    def __init__(self, width):
        super().__init__()
        d = _TEMPORAL_WIDTH
        # A private CPU stream keeps every existing backbone/LoRA draw unchanged.
        factory = dict(device='cpu', dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(10)
            self.down = nn.Linear(width, d, bias=False, **factory)
            self.position = nn.Parameter(torch.empty(_TEMPORAL_TOKENS, d, **factory))
            nn.init.normal_(self.position, std=.02)
            self.qkv = nn.Linear(d, 3 * d, bias=False, **factory)
            self.up = nn.Linear(d, width, bias=False, **factory)
            nn.init.zeros_(self.up.weight)

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != _TEMPORAL_TOKENS:
            raise ValueError('Temporal attention requires 16 ordered motion tokens per video')
        hidden = self.down(x.to(self.down.weight.dtype))
        hidden = hidden + self.position.to(hidden.dtype)
        q, k, v = self.qkv(hidden).unsqueeze(1).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        return x + self.up(attended).to(x.dtype)


class _SelectiveTemporal(_TemporalResidual):
    """Hard, per-example bypass with a sigmoid straight-through derivative."""

    def __init__(self, width):
        super().__init__(width)
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(2 * width, 1, device='cpu', dtype=torch.float32)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x, question):
        # Detach the routing features: the gate learns from the answer loss without
        # adding a second gradient path through the visual embeddings.
        change = x.detach().float().diff(dim=1).abs().mean(dim=1)
        inputs = torch.cat((question, F.normalize(change, dim=-1)), dim=-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logit = self.gate(inputs).squeeze(-1)
            active = logit >= 0
        if torch.is_grad_enabled():
            prob = logit.sigmoid()
            weight = active.float() + (prob - prob.detach())
            value = super().forward(x)
            return x + weight.to(x.dtype)[:, None, None] * (value - x), active
        # At deployment only the active subset runs temporal attention.
        indices = active.nonzero(as_tuple=True)[0]
        if not len(indices):
            return x, active
        if len(indices) == len(x):
            return super().forward(x), active
        value = super().forward(x.index_select(0, indices))
        return x.index_copy(0, indices, value), active


@torch.no_grad()
def _question_context(encoder, args, kwargs):
    # The native encoder passes only video tensors into VisualEmbedding. Capture
    # the aligned question before it slices visual rows by expert.
    ids = kwargs.get('input_ids', args[0] if args else None)
    mask = ids.ne(encoder.config.pad_token_id)
    tokens = encoder.embed_tokens(ids).float()
    mean = tokens.masked_fill_(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    encoder.visual_embedding.bank.question = F.normalize(mean, dim=-1)


def _visual_dispatch(visual, bank, names):
    dispatch, _ = _native_dispatch()
    if bank.arm != 'S0-1':
        return dispatch(visual, bank, names)

    class RoutedVisual(dispatch):
        def _expert_forward(self, expert, *args, route=None, **kwargs):
            values = super()._expert_forward(expert, *args, **kwargs)
            if 'temporal' not in self.bank.modules:
                return values
            temporal = self.bank.modules['temporal'][expert]
            if not isinstance(temporal, _SelectiveTemporal):
                return temporal(values)
            if route is None:
                values, on = temporal(values, self.bank.question)
                self.bank.temporal_mass = on.float()
            else:
                rows, weights = route
                values, on = temporal(values, self.bank.question.index_select(0, rows))
                self.bank.temporal_mass.index_add_(0, rows, weights.float() * on)
            return values

        def forward(self, feats, pos, *order_ids):
            if self.bank.mode != 'mixture':
                return super().forward(feats, pos, *order_ids)
            # Visual LayerNorm belongs to each expert. Mix the normalized outputs,
            # not the projection matrices or the raw video features.
            result = None
            if hasattr(self.bank, 'question'):
                self.bank.temporal_mass = self.bank.question.new_zeros(len(feats))
            for expert, rows, weights in self.bank.route.for_batch(len(feats)):
                orders = [x if x is None or x.size(0) == 1 else x.index_select(0, rows) for x in order_ids]
                values = self._expert_forward(expert, feats.index_select(0, rows), pos.index_select(0, rows), *orders,
                                              route=(rows, weights))
                if result is None:
                    result = values.new_zeros((len(feats), *values.shape[1:]))
                result.index_add_(0, rows, values * weights.to(values.dtype)[:, None, None])
            return result

    return RoutedVisual(visual, bank, names)


def attach_come(model, arm, rank=8, alpha=16, *, allow_tiny=False, keep_factors=False, answer_head=False,
                temporal=False, selective=False):
    """Install the block projections and optional answer and temporal residuals."""
    from ours_core.come_lora import CoMEBank, ConsolidatedLoRALinear, ResidualLoRALinear

    if arm not in ('S0-0', 'S0-1', 'S0-2', 'S0-3', 'S0-4'):
        raise ValueError(f'unknown Stage 0 arm: {arm}')
    if selective and not temporal:
        raise ValueError('Selective gating needs the temporal adapter')
    if temporal and (arm != 'S0-1' or not answer_head):
        raise ValueError('Temporal attention requires the independent S0-1 bank with answer_head=True')
    encoder = model.config.num_layers
    decoder = model.config.num_decoder_layers or encoder
    if not allow_tiny and (encoder, decoder, model.config.d_model, model.config.d_ff) != (12, 12, 768, 3072):
        raise RuntimeError('Stage 0 requires the native T5-base architecture')
    come = arm in ('S0-3', 'S0-4')
    targets = {}
    streams = {}
    for side, depth in (('encoder', encoder), ('decoder', decoder)):
        for block in range(depth):
            root = f'{side}.block.{block}.layer.'
            for key in ('q', 'v'):
                targets[root + '0.SelfAttention.' + key] = come
            if side == 'decoder':
                for key in ('q', 'v', 'o'):
                    targets[root + '1.EncDecAttention.' + key] = False
                streams[root + '1.EncDecAttention.o'] = block + 1
            if arm != 'S0-0':
                for slot, key in enumerate(('wi', 'wo')):
                    name = root + ('1' if side == 'encoder' else '2') + '.DenseReluDense.' + key
                    targets[name] = come
                    streams[name] = decoder + 1 + (block + (encoder if side == 'decoder' else 0)) * 2 + slot
    if answer_head:
        if arm != 'S0-1' or model.lm_head.weight is not model.shared.weight:
            raise ValueError('Answer LoRA requires the independent FFN bank and tied T5 vocabulary')
        # Only wrap the projection. The question and decoder embeddings keep the
        # original shared tensor; this extra factor must not advance the bank RNG.
        targets['lm_head'] = False
        streams['lm_head'] = decoder + 1 + 2 * (encoder + decoder)
    found = {k: p for k, p in model.named_modules() if k in targets and isinstance(p, nn.Linear)}
    if set(found) != set(targets):
        raise RuntimeError(f'missing native Stage 0 linears: {sorted(targets.keys() - found.keys())}')
    visual = model.encoder.visual_embedding
    components = nn.ModuleDict({k: v for k, v in visual.named_children() if k != 'obj_order_embedding'})
    if not {'feat_embedding', 'absolute_vis_pos_embedding'} <= components.keys():
        raise RuntimeError('missing native visual embedding components')
    if getattr(visual, 'obj_order_embedding', model.shared) is not model.shared:
        raise RuntimeError('object-order embedding is not tied to model.shared')
    native_names = tuple(components)
    if temporal:
        module = _SelectiveTemporal if selective else _TemporalResidual
        components['temporal'] = module(model.config.d_model).to(model.shared.weight.device).requires_grad_(False)
    model.requires_grad_(False)
    projections = {}
    for name, base in found.items():
        p = (ConsolidatedLoRALinear(base, rank, alpha, keep_factors=keep_factors)
             if targets[name] else ResidualLoRALinear(base, rank, alpha))
        p.init_stream = streams.get(name)
        parent, _, leaf = name.rpartition('.')
        setattr(model.get_submodule(parent), leaf, p)
        projections[name] = p
    bank = CoMEBank(model, arm, projections, components)
    if bank.independent_visual:
        wrapper = _visual_dispatch(visual, bank, native_names)
        wrapper.add_module('experts', bank.modules)
        model.encoder.visual_embedding = wrapper
        if selective:
            model.encoder.register_forward_pre_hook(_question_context, with_kwargs=True)
    model.eval()
    return bank


@torch.no_grad()
def come_routed_test_step(model, bank, router, batch, *, top_k=1, tau=1., **generation_kwargs):
    """Route by embedding features, never task labels. Soft top-2 calls native test_step once."""
    if top_k not in (1, 2) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('expected K=1/2 and a finite positive temperature')
    if top_k == 2 and bank.arm != 'S0-3':
        raise ValueError('soft top-2 uses the CoME checkpoint')
    if router.num_experts != bank.num_experts or bank.mode != 'single':
        raise RuntimeError('routed evaluation needs a fitted router and matching active stage bank')
    model.eval()
    features = embedding_router_features(model, batch)
    with torch.autocast(device_type=features.device.type, enabled=False):
        x = router._features(features)
        scores = (x - router.center.to(x.device)) @ router.weight.to(x.device) + router.prior.to(x.device)
        # Stable ordering agrees with ridge argmax's lowest-index tie rule.
        ids = scores.argsort(dim=1, descending=True, stable=True)[:, :top_k]
        weights = (scores.gather(1, ids) / tau).softmax(dim=1) if top_k == 2 else None
    active = bank.active
    try:
        if top_k == 2:
            bank.set_mixture(ids, weights)
            result = model.test_step(batch, **generation_kwargs)
            result['expert_ids'] = ids.cpu()
            return result
        _, slice_batch = _native_dispatch()
        ids = ids[:, 0].cpu()
        answers, token_rows = [None] * len(ids), [None] * len(ids)
        for expert in ids.unique().tolist():
            rows = (ids == expert).nonzero(as_tuple=True)[0]
            bank.set_active(expert)
            out = model.test_step(slice_batch(batch, rows, len(ids)), **generation_kwargs)
            if len(out['pred_ans']) != len(rows):
                raise RuntimeError('native generation returned the wrong number of answers')
            for j, row in enumerate(rows.tolist()):
                answers[row] = out['pred_ans'][j]
                if 'token_ids' in out:
                    token_rows[row] = out['token_ids'][j]
        result = {'pred_ans': answers, 'expert_ids': ids}
        if all(row is not None for row in token_rows):
            result['token_ids'] = nn.utils.rnn.pad_sequence(token_rows, batch_first=True,
                                                           padding_value=model.config.pad_token_id)
        return result
    finally:
        bank.set_active(active)
