"""CoME task-boundary consolidation and expansion. The backbone is never checkpointed."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .lora import LoRABankLinear


def _freeze(module):
    module.requires_grad_(False)
    for parameter in module.parameters():
        parameter.grad = None


def _snapshot(tensor):
    return tensor.detach().to(device="cpu", copy=True)


def _state(module):
    return {k: _snapshot(v) for k, v in module.state_dict().items()}


def _keys(mapping, expected, name):
    if not isinstance(mapping, dict) or set(mapping) != set(expected):
        raise RuntimeError(f"CoME checkpoint {name} keys differ")


def _merge(previous, update, first):
    """In-place fp32 recurrence. A zero previous displacement after t=0 is not a first task."""
    s, alpha, c = 0., 1., 0.
    if not first:
        dot = torch.dot(previous.reshape(-1), update.reshape(-1))
        norm = torch.linalg.vector_norm(previous)
        cosine = dot / (norm * torch.linalg.vector_norm(update) + 1e-12)
        s = cosine.clamp(-1., 1.).item()
        alpha = .08 + (.30 - .08) * max(0., s)
        if s < 0.:
            c = (dot / (norm.square() + 1e-12)).item()
    previous.mul_(1. - alpha * c).add_(update, alpha=alpha)
    return {"s": s, "alpha": alpha, "projected": s < 0., "c": c}


class _Projection(LoRABankLinear):
    @property
    def weight(self):
        # T5DenseActDense inspects wo.weight.dtype before invoking the projection.
        return self.base.weight


class ConsolidatedLoRALinear(_Projection):
    """Immutable W0 + cumulative displacement + one fresh trainable BA/r term."""

    def __init__(self, base, rank=8, alpha=16, *, keep_factors=False):
        super().__init__(base, rank, alpha)
        self.register_buffer("accumulated", torch.zeros_like(base.weight, dtype=torch.float32))
        # Materialize W_eff once per boundary, not once per token or forward pass.
        self.register_buffer("effective", None, persistent=False)
        self.history = []
        self.keep_factors = keep_factors
        self.factors = []

    def begin_task(self):
        if self.A:
            raise RuntimeError("consolidate the pending trunk update first")
        stream = self.init_stream
        if stream is not None:
            self.init_stream += len(self.history) * 132
        try:
            super().add_expert()
        finally:
            self.init_stream = stream

    def forward(self, x):
        result = self.base(x) if self.effective is None else F.linear(x, self.effective, self.base.bias)
        if self.A:
            result = result + (self.alpha / self.rank) * F.linear(F.linear(x, self.A[0]), self.B[0])
        return result

    def _refresh_effective(self):
        self.effective = (self.base.weight.detach() + self.accumulated).to(self.base.weight.dtype)

    @torch.no_grad()
    def consolidate(self):
        if len(self.A) != 1:
            raise RuntimeError("no pending trunk update")
        with torch.autocast(device_type=self.base.weight.device.type, enabled=False):
            update = (self.B[0].float() @ self.A[0].float()).mul_(self.alpha / self.rank)
            stats = _merge(self.accumulated, update, not self.history)
        if self.keep_factors:
            self.factors.append((_snapshot(self.A[0]), _snapshot(self.B[0])))
        self.history.append(stats)
        _freeze(self.A)
        _freeze(self.B)
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        self._refresh_effective()
        return dict(stats)

    def reconstruct_delta(self):
        """Exact alternative representation on CPU (no SVD or factor averaging)."""
        if len(self.factors) != len(self.history):
            raise RuntimeError("factor history was not requested")
        delta = torch.zeros(self.base.weight.shape, dtype=torch.float32)
        with torch.autocast(device_type="cpu", enabled=False):
            for (a, b), row in zip(self.factors, self.history):
                delta.mul_(1 - row['alpha'] * row['c']).add_(
                    (b.float() @ a.float()).mul_(self.alpha / self.rank), alpha=row['alpha'])
        return delta


class _BatchRoute:
    """Group selected rows once; generation repeats each input contiguously across its beams."""

    def __init__(self, indices, weights):
        self.batch = len(indices)
        self.groups = {}
        groups = []
        # Variable-k batches have zero-weight padding. Never execute padded experts.
        active = weights != 0
        for expert in indices[active].unique().tolist():
            rows, slots = ((indices == expert) & active).nonzero(as_tuple=True)
            groups.append((expert, rows, weights[rows, slots]))
        self.groups[1] = groups

    def for_batch(self, n):
        beams, rem = divmod(n, self.batch)
        if rem or not beams:
            raise RuntimeError("decoder batch is not a beam expansion of the routed batch")
        if beams not in self.groups:
            self.groups[beams] = [(expert, (rows[:, None] * beams + torch.arange(beams, device=rows.device)).flatten(),
                                   weights.repeat_interleave(beams)) for expert, rows, weights in self.groups[1]]
        return self.groups[beams]


class ResidualLoRALinear(_Projection):
    """Warm independent residuals; mix complete BA updates, not A and B separately."""

    def add_expert(self):
        return self._add_residual(None)

    @torch.no_grad()
    def _add_residual(self, rank, source=-1):
        # self.rank stays the configured reference rank: alpha / rank is the
        # scale of every BA, independent of the actual task factor width.
        width = self.rank if rank is None else rank
        prev = self.A[source].shape[0] if self.A else 0
        if prev and source == -1:
            source = len(self.A) - 1
        warm = prev if prev <= width else min(width, self.base.in_features, self.base.out_features)
        # Preserve ordinary fixed-rank expansions' initialization/RNG trajectory.
        task = self._append_expert(width, 0 if rank is None and prev == width else warm)
        if prev and prev <= width:
            self.A[-1][:prev].copy_(self.A[source])
            self.B[-1][:, :prev].copy_(self.B[source])
        elif prev:
            # BA = Qb (Rb Ra^T) Qa^T. Only its rank-sized core needs an SVD.
            with torch.autocast(device_type=self.base.weight.device.type, enabled=False):
                qb, rb = torch.linalg.qr(self.B[source].float())
                qa, ra = torch.linalg.qr(self.A[source].T.float())
                u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
                self.A[-1][:warm].copy_(vh[:warm] @ qa.T)
                self.B[-1][:, :warm].copy_((qb @ u[:, :warm]).mul_(s[:warm]))
        self.active, self.mode = task, 'single'
        return task

    def __init__(self, base, rank=8, alpha=16):
        super().__init__(base, rank, alpha)
        self.shared = None

    def forward(self, x):
        result = self.base(x) if self.mode == 'mixture' else super().forward(x)
        if self.shared is not None and self.mode != 'off':
            result = result + (self.alpha / self.rank) * self.shared(x)
        if self.mode != 'mixture':
            return result
        for expert, rows, w in self.route.for_batch(len(x)):
            update = F.linear(F.linear(x.index_select(0, rows), self.A[expert]), self.B[expert])
            weighted = update * w.to(update.dtype).view(-1, *([1] * (update.ndim - 1)))
            result.index_add_(0, rows, weighted, alpha=self.alpha / self.rank)
        return result


class CoMEBank:
    """Non-owning coordinator. Task-boundary checkpoints exclude W0 and derived effective weights."""

    def __init__(self, model, arm, projections, visual):
        self.model = model
        self.arm = 'S0-3' if arm == 'S0-4' else arm
        self.eval_only = arm == 'S0-4'
        self.projections = projections
        self.trunk = {k: p for k, p in projections.items() if isinstance(p, ConsolidatedLoRALinear)}
        self.residual = {k: p for k, p in projections.items() if isinstance(p, ResidualLoRALinear)}
        self.visual = visual  # selected native components only; excludes the tied shared token embedding
        self.independent_visual = self.arm in ('S0-0', 'S0-1')
        self.modules = nn.ModuleDict({k: nn.ModuleList() for k in visual} if self.independent_visual else {})
        self.anchor = {}
        self.previous = {}
        self.visual_history = []
        self.active = None
        self.mode = 'off'
        self.deployed = False

    @property
    def num_experts(self):
        return len(next(iter(self.residual.values())).A)

    def add_expert(self, *, rank=None, source=None):
        """Start a task from the latest or a selected prior independent expert."""
        if self.eval_only or self.deployed:
            raise RuntimeError('evaluation-only bank')
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
                raise ValueError('rank must be a positive integer')
            if not self.independent_visual:
                raise ValueError('task rank requires an independent bank')
        task = self.num_experts
        if source is not None and (not self.independent_visual or type(source) is not int or not 0 <= source < task):
            raise ValueError('Expected a prior independent source expert')
        parent = task - 1 if source is None else source
        if self.trunk and len(self.visual_history) != task:
            raise RuntimeError('consolidate the pending task before expansion')
        if self.independent_visual:
            for name, experts in self.modules.items():
                if experts:
                    _freeze(experts[-1])
                template = experts[parent] if task else self.visual[name]
                experts.append(copy.deepcopy(template).requires_grad_(True))
        else:
            _freeze(self.visual)
            self.visual.requires_grad_(self.arm == 'S0-3' or task == 0)
            if self.trunk and task:
                self.previous = {k: p.detach().clone() for k, p in self.visual.named_parameters()}
        for p in self.projections.values():
            if isinstance(p, ResidualLoRALinear):
                p._add_residual(rank, parent)
            else:
                p.begin_task()
        self.set_active(task)
        return task

    def attach_shared_ffn(self):
        """One additive rank-r correction per FFN projection, common to all tasks."""
        shared = nn.ModuleDict()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(10)
            for name, p in self.residual.items():
                if '.DenseReluDense.' not in name:
                    continue
                branch = nn.Sequential(nn.Linear(p.base.in_features, p.rank, bias=False),
                                       nn.Linear(p.rank, p.base.out_features, bias=False))
                nn.init.zeros_(branch[1].weight)
                p.shared = branch.to(p.base.weight)
                shared[name.replace('.', '_')] = p.shared
        return shared

    def trainable_parameters(self):
        return (p for p in self.model.parameters() if p.requires_grad)

    def set_active(self, task):
        if isinstance(task, bool) or not isinstance(task, int) or not 0 <= task < self.num_experts:
            raise ValueError('invalid CoME task')
        self.active, self.mode = task, 'single'
        self.route = None
        for p in self.residual.values():
            p.active, p.mode, p.route = task, 'single', None

    def set_mixture(self, indices, weights, *, blocks=None):
        if self.arm not in ('S0-1', 'S0-3'):
            raise RuntimeError('soft routing requires the full FFN bank or CoME shared trunk')
        if (indices.ndim != 2 or not len(indices) or indices.shape != weights.shape or indices.shape[1] < 1
                or indices.dtype != torch.long or indices.device != weights.device
                or indices.min() < 0 or indices.max() >= self.num_experts):
            raise ValueError('invalid batched CoME routing indices or weights')
        visual = _BatchRoute(indices, weights)
        if blocks is not None:
            depth = self.model.config.num_layers
            total = depth + (self.model.config.num_decoder_layers or depth)
            ids, mass = blocks
            if (self.arm != 'S0-1' or ids.shape != (total, *indices.shape) or mass.shape != ids.shape
                    or ids.dtype != torch.long or ids.device != indices.device or mass.device != weights.device
                    or ids.min() < 0 or ids.max() >= self.num_experts):
                raise ValueError('invalid per-block S0-1 routing')
            routes = [_BatchRoute(i, w) for i, w in zip(ids, mass)]
        self.route = visual
        self.mode, self.active = 'mixture', None
        for name, p in self.residual.items():
            route = visual
            if blocks is not None:
                if name == 'lm_head':
                    route = routes[-1]
                else:
                    side, _, block, _ = name.split('.', 3)
                    route = routes[int(block) + (depth if side == 'decoder' else 0)]
            p.mode, p.route = 'mixture', route

    @torch.no_grad()
    def consolidate(self):
        task = self.num_experts - 1
        if not self.trunk or task < 0 or len(self.visual_history) != task or self.deployed:
            raise RuntimeError('no pending CoME task to consolidate')
        stats = {name: p.consolidate() for name, p in self.trunk.items()}
        visual_stats = {}
        for name, param in self.visual.named_parameters():
            if task == 0:
                self.anchor[name] = param.detach().float().clone()
                row = {'s': 0., 'alpha': 1., 'projected': False, 'c': 0.}
            else:
                anchor = self.anchor[name].to(param.device)
                last = self.previous.pop(name)
                delta = last.float() - anchor
                row = _merge(delta, param.float() - last.float(), False)
                param.copy_(anchor + delta)
            visual_stats['encoder.visual_embedding.' + name] = row
        self.visual_history.append(visual_stats)
        stats.update(visual_stats)
        _freeze(self.visual)
        self.set_active(task)
        return stats

    def deployment_parameter_count(self):
        """Extra scalars over the in-place merged backbone (router memory reported separately)."""
        visual = self.modules if self.independent_visual else self.visual
        return sum(p.numel() for p in visual.parameters()) + sum(
            t.numel() for p in self.residual.values() for factors in (p.A, p.B) for t in factors)

    @torch.no_grad()
    def merge_for_deployment(self):
        """Terminal operation. Fold shared updates into W0 and release all training-only trunk storage."""
        if self.arm != 'S0-3' or not self.num_experts or len(self.visual_history) != self.num_experts or self.deployed:
            raise RuntimeError('in-place deployment requires a completed CoME stage')
        for name, p in self.trunk.items():
            parent, _, leaf = name.rpartition('.')
            p.base.weight.copy_(p.effective)
            setattr(self.model.get_submodule(parent), leaf, p.base)
            del self.projections[name]
        self.trunk.clear()
        self.anchor.clear()
        _freeze(self.model)
        self.deployed = True

    def bank_state_dict(self):
        if not self.num_experts or self.deployed or (self.trunk and len(self.visual_history) != self.num_experts):
            raise RuntimeError('save a task-boundary checkpoint before deployment')
        # Omitted tasks use each projection's configured rank, just as in v1.
        overrides = {i: a.shape[0] for p in self.residual.values() for i, a in enumerate(p.A)
                     if a.shape[0] != p.rank}
        return {'version': 2 if overrides else 1, **({'rank_overrides': overrides} if overrides else {}),
                'arm': self.arm, 'num_experts': self.num_experts,
                'config': {k: (p.rank, p.alpha) for k, p in self.projections.items()},
                'residual': {k: {'A': _state(p.A), 'B': _state(p.B)} for k, p in self.residual.items()},
                'trunk': {k: {'delta': _snapshot(p.accumulated), 'history': copy.deepcopy(p.history),
                              'factors': [tuple(_snapshot(v) for v in pair) for pair in p.factors],
                              'keep_factors': p.keep_factors} for k, p in self.trunk.items()},
                'visual': _state(self.modules if self.independent_visual else self.visual),
                'anchor': {k: _snapshot(p) for k, p in self.anchor.items()},
                'visual_history': copy.deepcopy(self.visual_history)}

    @torch.no_grad()
    def load_bank_state_dict(self, state, strict=True, *, append=False):
        if not strict or self.deployed or (self.trunk and len(self.visual_history) != self.num_experts):
            raise RuntimeError('strict reload requires an undeployed bank at a task boundary')
        fields = {'version', 'arm', 'num_experts', 'config', 'residual', 'trunk', 'visual', 'anchor', 'visual_history'}
        if isinstance(state, dict) and state.get('version') == 2:
            fields.add('rank_overrides')
        _keys(state, fields, 'top-level')
        count = state['num_experts']
        if append and (self.arm != 'S0-1' or count != self.num_experts + 1):
            raise RuntimeError('Expected next chronological S0-1 checkpoint')
        if (type(state['version']) is not int or state['version'] not in (1, 2) or state['arm'] != self.arm
                or type(count) is not int or count < 1
                or state['config'] != {k: (p.rank, p.alpha) for k, p in self.projections.items()}):
            raise RuntimeError('CoME checkpoint architecture, version or task count differs')
        overrides = state.get('rank_overrides', {})
        if state['version'] == 2 and (not self.independent_visual or not isinstance(overrides, dict)
                or not overrides or any(type(i) is not int or not 0 <= i < count or type(r) is not int or r < 1
                                        for i, r in overrides.items())):
            raise RuntimeError('invalid CoME task rank overrides')
        _keys(state['residual'], self.residual, 'residual')
        _keys(state['trunk'], self.trunk, 'trunk')
        tasks = {str(i) for i in range(count)}
        for k, p in self.residual.items():
            src = state['residual'][k]
            _keys(src, ('A', 'B'), 'residual factors')
            for kind in ('A', 'B'):
                _keys(src[kind], tasks, 'residual tasks')
                for i in range(count):
                    rank = overrides.get(i, p.rank)
                    shape = (rank, p.base.in_features) if kind == 'A' else (p.base.out_features, rank)
                    value = src[kind][str(i)]
                    if not isinstance(value, torch.Tensor) or value.shape != shape:
                        raise RuntimeError('CoME residual factor shape differs: ' + k)
                    if append and i < count - 1 and getattr(p, kind)[i].shape != shape:
                        raise RuntimeError('CoME chronological prefix rank differs: ' + k)
        params = dict(self.visual.named_parameters()) if self.trunk else {}
        _keys(state['anchor'], params, 'visual anchor')
        if len(state['visual_history']) != (count if self.trunk else 0):
            raise RuntimeError('wrong number of visual merges')
        for stage in state['visual_history']:
            _keys(stage, ('encoder.visual_embedding.' + k for k in params), 'visual history')
            for row in stage.values():
                _keys(row, ('s', 'alpha', 'projected', 'c'), 'visual coefficients')
        for k, p in params.items():
            if state['anchor'][k].shape != p.shape:
                raise RuntimeError('visual anchor shape mismatch: ' + k)
            self.anchor[k] = state['anchor'][k].detach().to(device=p.device, copy=True)
        self.visual_history = copy.deepcopy(state['visual_history'])
        for k, p in self.trunk.items():
            src = state['trunk'][k]
            _keys(src, ('delta', 'history', 'factors', 'keep_factors'), 'trunk layer')
            if (src['delta'].shape != p.accumulated.shape or len(src['history']) != count
                    or src['keep_factors'] != p.keep_factors or len(src['factors']) != (count if p.keep_factors else 0)):
                raise RuntimeError('trunk shape or merge history differs: ' + k)
            for row in src['history']:
                _keys(row, ('s', 'alpha', 'projected', 'c'), 'trunk coefficients')
            p.factors.clear()
            for a, b in src['factors']:
                if a.shape != (p.rank, p.base.in_features) or b.shape != (p.base.out_features, p.rank):
                    raise RuntimeError('trunk factor shape differs: ' + k)
                p.factors.append((_snapshot(a), _snapshot(b)))
            p.history = copy.deepcopy(src['history'])
            p.accumulated.copy_(src['delta'])
            p._refresh_effective()
        # Loading is not a training expansion: do not draw random A factors or warm-copy
        # previous tasks. In particular 8 -> 1 -> 2 evaluation must not advance trainer RNG.
        for name, experts in self.modules.items():
            del experts[count:]
            while len(experts) < count:
                experts.append(copy.deepcopy(self.visual[name]))
            _freeze(experts)
        for k, p in self.residual.items():
            for kind in ('A', 'B'):
                factors = getattr(p, kind)
                if len(factors) > count:
                    factors = nn.ParameterList(list(factors)[:count])
                    setattr(p, kind, factors)
                # Appending must not revert refitted ancestors in the source checkpoint.
                for i in range(count - 1 if append else 0, count):
                    value = state['residual'][k][kind][str(i)]
                    if i == len(factors) or factors[i].shape != value.shape:
                        param = nn.Parameter(p.base.weight.new_empty(value.shape), requires_grad=False)
                        if i == len(factors):
                            factors.append(param)
                        else:
                            factors[i] = param
                    factors[i].copy_(value)
                _freeze(factors)
                factors[-1].requires_grad_(not self.eval_only)
        if append:
            for name, experts in self.modules.items():
                prefix = f'{name}.{count - 1}.'
                experts[-1].load_state_dict({k[len(prefix):]: v for k, v in state['visual'].items()
                                             if k.startswith(prefix)}, strict=True)
        else:
            (self.modules if self.independent_visual else self.visual).load_state_dict(state['visual'], strict=True)
        if not self.independent_visual:
            _freeze(self.visual)
        else:
            for experts in self.modules.values():
                experts[-1].requires_grad_(not self.eval_only)
        self.set_active(count - 1)
