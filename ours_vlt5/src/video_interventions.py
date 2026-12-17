"""Input perturbations and output-path ablations for the frozen S0-21 bank."""
import hashlib
import random
from contextlib import contextmanager
from functools import lru_cache

import torch


_SEED = 10
_TOKENS = 16
_IDENTITY = tuple(range(_TOKENS))


def donor_map(video_ids):
    """Shuffle distinct string IDs, then use the next ID around that cycle."""
    cycle = sorted(set(video_ids))
    if len(cycle) == 1:
        raise ValueError('a non-self donor requires at least two distinct videos')
    random.Random(_SEED).shuffle(cycle)
    return {v: cycle[(i + 1) % len(cycle)] for i, v in enumerate(cycle)}


@lru_cache(maxsize=4096)
def _token_order(video_id):
    digest = hashlib.sha256(f'{_SEED}:{video_id}'.encode('utf-8')).digest()
    shuffled = list(_IDENTITY)
    random.Random(int.from_bytes(digest, 'big')).shuffle(shuffled)
    order = tuple(shuffled)
    return (1, 0, *_IDENTITY[2:]) if order == _IDENTITY else order


def perturb(kind, feats, video_ids, donors, dataset):
    """Return perturbed CPU float32 motion tokens and the supplied video IDs."""
    if feats.ndim != 3 or feats.shape[:2] != (len(video_ids), _TOKENS):
        raise ValueError('expected [batch, 16, features] aligned with video_ids')
    if kind == 'V1':
        changed = torch.zeros_like(feats, device='cpu', dtype=torch.float32)
    elif kind == 'V2':
        video_ids = [donors[v] for v in video_ids]
        changed = torch.stack([torch.as_tensor(dataset.get_video_feature(v), device='cpu', dtype=torch.float32)
                               for v in video_ids])
    elif kind == 'V3':
        orders = torch.tensor([_token_order(v) for v in video_ids], dtype=torch.long, device='cpu')
        rows = torch.arange(len(video_ids), device='cpu')[:, None]
        changed = feats.to(device='cpu', dtype=torch.float32)[rows, orders]
    elif kind == 'V4':
        changed = feats.to(device='cpu', dtype=torch.float32).mean(dim=1, keepdim=True).expand_as(feats)
    else:
        raise ValueError(f'unknown video perturbation: {kind}')
    return changed, video_ids


_ATTENTION_OR_FFN = {
    'V5-encoder': ('encoder.', '.SelfAttention.'),
    'V5-decoder': ('decoder.', '.SelfAttention.'),
    'V5-cross': ('decoder.', '.EncDecAttention.'),
    'V5-ffn': ('', '.DenseReluDense.'),
}


@contextmanager
def ablate(bank, condition):
    """Bypass selected S0-21 adaptations without altering routes or weights."""
    if bank.mode != 'mixture':
        raise ValueError('install the original mixture before ablating the bank')
    visual = condition in ('V5-visual', 'V5-backbone')
    if condition in ('V5-lora', 'V5-backbone'):
        layers = bank.residual.values()
    elif condition == 'V5-visual':
        layers = ()
    elif condition == 'V5-head':
        layers = (bank.residual['lm_head'],)
    elif condition in _ATTENTION_OR_FFN:
        side, target = _ATTENTION_OR_FFN[condition]
        layers = (p for name, p in bank.residual.items() if name.startswith(side) and target in name)
    else:
        raise ValueError(f'unknown video ablation: {condition}')

    # set_mixture installs independent modes on the visual dispatcher and each
    # residual. 'off' calls their native bases; it also skips any shared FFN.
    previous = [(p, p.mode) for p in layers]
    mode = bank.mode
    try:
        if visual:
            bank.mode = 'off'
        for p, _ in previous:
            p.mode = 'off'
        yield
    finally:
        for p, old in previous:
            p.mode = old
        if visual:
            bank.mode = mode
