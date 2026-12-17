"""S0-23/26/27: expand-only task and answer-utility prototypes on frozen features."""
import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_come import _answer_nll
from .come_vlt5 import embedding_router_features


@torch.no_grad()
def expert_nll(model, bank, batch, inputs):
    ids = inputs['input_ids']
    labels = batch['target_ids'].to(ids.device)
    mask = labels.ne(-100)
    visual = (inputs['vis_feats'], batch['boxes'].to(ids.device))

    def encode():
        return model.encoder(input_ids=ids, vis_inputs=visual, return_dict=True)

    # A private encoder or visual projection must run under the corresponding expert.
    shared = None if bank.independent_visual else encode()
    active = bank.active
    try:
        losses = []
        for expert in range(bank.num_experts):
            bank.set_active(expert)
            losses.append(_answer_nll(model, encode() if shared is None else shared, ids, labels, mask))
        return torch.stack(losses, dim=1)
    finally:
        bank.set_active(active)


def _logits(features, heads):
    # -||x-c||² / .2, omitting the common -||x||² / .2. No [B,T,2816] tensor.
    centers = torch.stack(list(heads))
    return (2 * (features @ centers.T) - centers.square().sum(-1)) / .2


class ExpandRouter(nn.Module):
    """One independent fixed-width radial head per seen task and enabled branch."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ('task', 'utility', 'both'):
            raise ValueError(f'Invalid expand-router mode: {mode}')
        self.mode = mode
        branches = ('task', 'utility') if mode == 'both' else (mode,)
        self.heads = nn.ModuleDict({name: nn.ParameterList() for name in branches})
        self.register_buffer('_prior_features', None, persistent=False)
        self.register_buffer('location', None, persistent=False)
        self.register_buffer('scale', None, persistent=False)
        self.correction = None

    @torch.no_grad()
    def calibrate(self, ridge, correction):
        """Fit derived statistics on the sealed, balanced training prefix only."""
        if (self.mode != 'task' or correction not in ('ridge', 'standardize')
                or len(self.heads['task']) != ridge.num_experts):
            raise ValueError('Calibration requires a matching frozen task-head bank')
        self.correction = correction
        if correction == 'standardize':
            train = torch.cat([x for x, _ in ridge.memory]).to(ridge.weight)
            z = _logits(train, self.heads['task'])
            std, self.location = torch.std_mean(z, dim=0, correction=0)
            self.scale = std.clamp_min_(1e-6)

    def expand(self, ridge):
        """Append on the fitted ridge device. For strict restore call once per saved task."""
        if self.correction:
            raise ValueError('Calibrate only after expanding all heads at this stage')
        self._prior_features = None
        for heads in self.heads.values():
            if len(heads):
                heads[-1].requires_grad_(False)
                heads[-1].grad = None
            heads.append(nn.Parameter(torch.zeros(2816, device=ridge.weight.device, dtype=torch.float32)))

    def forward(self, features, ridge):
        with torch.autocast(device_type=features.device.type, enabled=False):
            if self.correction:
                z = _logits(features.float(), self.heads['task'])
                if self.correction == 'ridge':
                    # The bounded residual can change pairwise log odds by at most one.
                    score = (features.float() - ridge.center) @ ridge.weight + ridge.prior
                    return (score / .1 + z.softmax(-1)).softmax(-1), z.new_ones(len(z))
                return ((z - self.location) / self.scale).softmax(-1), z.new_zeros(len(z))
            probs = [_logits(features.float(), heads).softmax(-1) for heads in self.heads.values()]
            prob = (probs[0] + probs[1]) * .5 if self.mode == 'both' else probs[0]
            weight = {'task': 1., 'utility': 0., 'both': .5}[self.mode]
            return prob, prob.new_full((len(prob),), weight)

    def loss(self, model, bank, ridge, batch):
        """One refit step. Only current training rows have answer labels; replay is feature-only."""
        current = bank.num_experts - 1
        if len(next(iter(self.heads.values()))) != bank.num_experts or ridge.num_experts != bank.num_experts:
            raise ValueError('Expand the router to the fitted bank stage before refitting')
        device = ridge.weight.device
        inputs = {key: batch[key].to(device) for key in ('input_ids', 'vis_feats')}
        features = embedding_router_features(model, inputs)
        if current and self._prior_features is None:
            # Keep this stage's sealed CPU memory on device for the refit, not in checkpoints.
            past = [x for x, task in ridge.memory if task < current]
            self._prior_features = (past[0] if len(past) == 1 else torch.cat(past)).to(features)
        teacher = None
        if current and 'utility' in self.heads:
            teacher = (-expert_nll(model, bank, batch, inputs) / .5).softmax(-1)

        with torch.autocast(device_type=features.device.type, enabled=False):
            losses = []
            for name, heads in self.heads.items():
                # Proper one-class location fit, not a one-way softmax with zero gradient.
                # A fixed width and no free offset keep the first head comparable to later ones.
                distance = (features - heads[-1]).square().sum(-1)
                if not current:
                    losses.append(distance.mean())
                    continue
                logp = _logits(features, heads).log_softmax(-1)
                if name == 'task':
                    supervised = (distance - logp[:, -1]).mean()
                else:
                    supervised = (teacher[:, -1] * distance - (teacher * logp).sum(-1)).mean()
                # KL(p_frozen || p_expanded) = -log(1 - p_new) on old features.
                old = _logits(self._prior_features, heads)
                replay = F.softplus(old[:, -1] - old[:, :-1].logsumexp(-1)).mean()
                losses.append(supervised + replay)
            return (losses[0] + losses[1]) * .5 if self.mode == 'both' else losses[0]
