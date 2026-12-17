"""CPU checks for the mixed bank's per-question execution, independent of GPU/readiness assets."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.rebuttal.zero_expert.model import ResidualMixer, distribution


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Identity()
        self.A = [torch.tensor([[1., 2.]]), torch.tensor([[-3., 4.]])]
        self.B = [torch.tensor([[2.], [-1.]]), torch.tensor([[5.], [0.]])]
        self.rank, self.alpha = 1, 2.

    def forward(self, x):
        return self.base(x)


class Visual(nn.Module):
    def forward(self, x, *, offset):
        return x + offset

    def _expert_forward(self, i, x, *, offset):
        return (x * (i + 1) - offset).relu() + i


@pytest.mark.parametrize('tokens', [1, 3])
@pytest.mark.parametrize('nproj', [2, 3], ids=['qv', 'qvo'])
def test_weighted_paths_and_cleanup(nproj, tokens):
    bank = SimpleNamespace(projections={i: Projection() for i in range(nproj)}, mode='off', num_experts=2)
    visual = Visual()
    mix = ResidualMixer(bank, visual)
    x = torch.arange(1., 1 + 3 * tokens * 2).reshape(3, tokens, 2)
    base = visual(x, offset=2.)
    p = torch.tensor([[0., 1.], [.25, .75], [1., 0.]])
    keep = torch.tensor([1., .5, 0.])
    with mix.applied(p, keep):
        for proj in bank.projections.values():
            deltas = [2. * F.linear(F.linear(x, a), b) for a, b in zip(proj.A, proj.B)]
            expected = x + keep[:, None, None] * sum(p[:, i, None, None] * v for i, v in enumerate(deltas))
            torch.testing.assert_close(proj(x), expected)
        expected = sum(p[:, i, None, None] * visual._expert_forward(i, x, offset=2.) for i in range(2))
        torch.testing.assert_close(visual(x, offset=2.), base * (1 - keep[:, None, None]) + expected * keep[:, None, None])
    # A failed generation must not contaminate the native control that follows it.
    with pytest.raises(RuntimeError, match='stopped'):
        with mix.applied(p):
            raise RuntimeError('stopped')
    for proj in bank.projections.values():
        torch.testing.assert_close(proj(x), x)
    torch.testing.assert_close(visual(x, offset=2.), base)


def test_entropy_uniform_underflow_and_offsets():
    scores = torch.tensor([[0.] * 8, [-1000.] * 7 + [1000.], [0., 0., 1., 2., 3., 4., 5., 6.]])
    p, h = distribution(scores)
    shifted, shifted_h = distribution(scores + 100.)
    torch.testing.assert_close(p, shifted)
    torch.testing.assert_close(h, shifted_h)
    assert h[0] == pytest.approx(1.) and h[1] == 0. and 0 < h[2] < 1
    assert torch.isfinite(h.sqrt()).all() and p[1, -1] == 1 and p[1, 0] == 0
    with pytest.raises(ValueError, match='ridge scores'):
        distribution(torch.tensor([[1., float('nan')]]))
