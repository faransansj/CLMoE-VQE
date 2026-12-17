"""Answer-supervised routing for the post-merge NExT-QA residual fit."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .come_vlt5 import embedding_router_features


ARMS = ('S0-5', 'S0-6', 'S0-7')


class UtilityRouter(nn.Module):
    """Only seen logits participate. A separate head controls reliance on ridge."""

    def __init__(self, blocks=0):
        super().__init__()
        # Do not advance the backbone/adapter RNG relative to S0-3.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(10)
            self.hidden = nn.Linear(2816, 128)
            self.head = nn.Linear(128, 9)
            self.offsets = nn.Linear(128, blocks) if blocks else None
            if self.offsets is not None:
                nn.init.zeros_(self.offsets.weight)
                nn.init.zeros_(self.offsets.bias)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[-1] = math.log(4.)

    def components(self, features, ridge):
        with torch.autocast(device_type=features.device.type, enabled=False):
            score = (features - ridge.center) @ ridge.weight + ridge.prior
            p_task = (score / .1).softmax(-1)
            hidden = F.gelu(self.hidden(features))
            out = self.head(hidden)
            p_answer = out[:, :ridge.num_experts].softmax(-1)
            logits = out[:, -1:]
            if self.offsets is not None:
                # Route 0 controls visual embeddings; each T5 block learns its own
                # example-conditioned log-odds correction, initially exactly zero.
                logits = torch.cat((logits, logits + self.offsets(hidden)), 1).T.unsqueeze(-1)
            return p_task, p_answer, logits.sigmoid()

    def forward(self, features, ridge):
        task, answer, gate = self.components(features, ridge)
        return gate * task + (1. - gate) * answer, gate.squeeze(-1)


def _top_two(prob):
    ids = prob.argsort(dim=-1, descending=True, stable=True)[..., :2]
    selected = prob.gather(-1, ids)
    return ids, selected / selected.sum(-1, keepdim=True)


def _variable_k(prob, policy):
    if policy == 'adaptive-k':
        ids = prob.argsort(dim=-1, descending=True, stable=True)[:, :4]
        weights = prob.gather(1, ids)
        # Include the expert that reaches 80% mass, then stop (at most four).
        weights[:, 1:] = weights[:, 1:].masked_fill(weights.cumsum(1)[:, :-1] >= .8, 0.)
    elif policy == 'confidence':
        ids, weights = _top_two(prob)
        # Confidence is conditional on the original S0-8 pair, not on the label.
        confident = weights[:, 0] >= .9
        weights[confident, 0] = 1.
        weights[confident, 1:] = 0.
        return ids, weights
    else:
        raise ValueError(f'Unknown routing policy: {policy}')
    return ids, weights / weights.sum(1, keepdim=True)


def _block_routes(task, answer, gate, depth):
    # Shift the learned task/answer odds from 2x to 1/2x over the full T5 stack.
    factor = torch.linspace(1., -1., depth, device=gate.device).exp2()[:, None, None]
    local = gate * factor / (gate * factor + (1. - gate))
    return _top_two(local * task + (1. - local) * answer)


def _kl(prob, target):
    # Average across questions and, for the learned router, all route sites.
    return F.kl_div(prob.clamp_min(1e-30).log(), target.expand_as(prob), reduction='sum') / (
        prob.numel() // prob.size(-1))


def _expert_diversity(bank):
    """Mean squared Frobenius cosine of current vs. old BA, without forming dense BA."""
    penalties = []
    with torch.autocast(device_type=next(iter(bank.residual.values())).base.weight.device.type, enabled=False):
        for p in bank.residual.values():
            a = torch.stack(tuple(p.A)).float()
            b = torch.stack(tuple(p.B)).float().transpose(1, 2)
            # <B_i A_i,B_j A_j> = sum((A_i A_j^T) * (B_i^T B_j)).
            inner = ((a[:-1] @ a[-1].T) * (b[:-1] @ b[-1].T)).sum((1, 2))
            norm2 = ((a @ a.transpose(1, 2)) * (b @ b.transpose(1, 2))).sum((1, 2))
            penalties.append(inner.square() / (norm2[:-1] * norm2[-1]).clamp_min(1e-20))
    return torch.stack(penalties).mean()


def _routes(prob):
    if prob.ndim == 2:
        return *_top_two(prob), None
    ids, weights = _top_two(prob)
    return ids[0], weights[0], (ids[1:], weights[1:])


@torch.no_grad()
def snapshot_routes(utility, ridge):
    """Freeze the old routing distribution before observing the new task."""
    features = torch.cat([x for x, _ in ridge.memory]).to(ridge.weight.device)
    previous, _ = utility(features, ridge)
    # Penalize sending old questions to the new expert, including the 1 -> 2 transition.
    return features, F.pad(previous, (0, 1))


def _answer_nll(model, encoded, ids, labels, mask):
    output = model(input_ids=ids, encoder_outputs=encoded, labels=labels, use_cache=False,
                   proto_update=False, return_dict=True)
    per_token = output['loss'].view_as(labels).float()
    return (per_token * mask).sum(1) / mask.sum(1).clamp_min(1)


def refit_loss(model, bank, ridge, utility, batch, *, joint, previous, diversity=0.):
    """Use every seen expert as a detached teacher, never a future or validation answer."""
    current = bank.num_experts - 1
    device = ridge.weight.device
    ids = batch['input_ids'].to(device)
    labels = batch['target_ids'].to(device)
    mask = labels.ne(-100)
    video = batch['vis_feats'].to(device)
    boxes = batch['boxes'].to(device)
    scores = batch['scores'].to(device)
    # A merged trunk is identical for every teacher. S0-1 instead has its own visual,
    # attention and FFN parameters per task: never reuse another expert's encoding.
    def encode():
        return model.encoder(input_ids=ids, vis_inputs=(video, boxes), return_dict=True)

    shared = not bank.independent_visual
    with torch.no_grad():
        encoded = encode() if shared else None
        features = embedding_router_features(model, {'input_ids': ids, 'vis_feats': video})

    def nll():
        return _answer_nll(model, encoded if shared else encode(), ids, labels, mask)

    prob, _ = utility(features, ridge)
    bank.set_active(current)
    try:
        anchor = nll()
        with torch.no_grad():
            teachers = []
            for expert in range(current):
                bank.set_active(expert)
                teachers.append(nll())
            teachers.append(anchor.detach())
            target = (-torch.stack(teachers, 1) / .5).softmax(-1)
        vqa = (anchor * scores).mean()
        if joint:
            # The anchor keeps the current residual trainable on rows where top-2 omits it.
            top, mass, blocks = _routes(prob)
            bank.set_mixture(top, mass, blocks=blocks)
            routed = nll()
            vqa = .5 * (vqa + (routed * scores).mean())
        loss = vqa + _kl(prob, target)
        if diversity:
            loss = loss + diversity * _expert_diversity(bank)
        if previous is not None:
            old_features, old_target = previous
            old_prob, _ = utility(old_features, ridge)
            loss = loss + _kl(old_prob, old_target)
        return loss
    finally:
        bank.set_active(current)


@torch.no_grad()
def routed_answers(model, bank, ridge, utility, batch, *, policy=None):
    if ridge.num_experts != bank.num_experts or bank.mode != 'single':
        raise RuntimeError('Adaptive routing requires a fitted ridge at the current bank stage')
    features = embedding_router_features(model, batch)
    blocks = None
    if policy == 'layer-wise':
        task, answer, g = utility.components(features, ridge)
        gate = g.squeeze(1)
        ids, weights = _top_two(g * task + (1. - g) * answer)
        depth = model.config.num_layers
        blocks = _block_routes(task, answer, g, depth + (model.config.num_decoder_layers or depth))
    else:
        prob, gate = utility(features, ridge)
        if policy is None:
            ids, weights, blocks = _routes(prob)
            if blocks is not None:
                gate = gate[0]
        else:
            ids, weights = _variable_k(prob, policy)
    active = bank.active
    try:
        bank.set_mixture(ids, weights, blocks=blocks)
        result = model.test_step(batch)
        result.update(expert_ids=ids.cpu(), expert_weights=weights.cpu(), ridge_weight=gate.cpu())
        if blocks is not None:
            result['block_ids'], result['block_weights'] = (x.transpose(0, 1).cpu().tolist() for x in blocks)
        return result
    finally:
        bank.set_active(active)
