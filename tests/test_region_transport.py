"""Numerical and anchor-locality regressions for constrained router expansion."""
import json
import math

import pytest
import torch

from ours_core.region_transport import region_targets


def _dense_reference(old, proposal):
    """Explicit destination distributions with an independent scalar solve per source."""
    n, k = old.shape
    supply, q = old.tolist(), proposal.tolist()
    top = [sorted(row, reverse=True) for row in supply]
    margin = [row[0] - row[1] if k > 1 else 0. for row in top]
    flows = old.new_zeros(n, k, k + 1)
    budgets, initial = [], []
    for j in range(k):
        cap = sum(row[j] * (1 - m) for row, m in zip(supply, margin))

        def allocate(dual):
            result = []
            for row, p, m in zip(supply, q, margin):
                weights = [max(v, 1e-12) * (1. if dest == j else math.exp(-m - dual))
                           for dest, v in enumerate(p)]
                total = sum(weights)
                result.append([row[j] * w / total for w in weights])
            return result

        def outgoing(allocation):
            return sum(v for row in allocation for dest, v in enumerate(row) if dest != j)

        allocation = allocate(0.)
        before = outgoing(allocation)
        if cap == 0.:
            allocation = allocate(math.inf)
        elif before > cap:
            lo, hi = 0., 1.
            while outgoing(allocate(hi)) > cap:
                hi *= 2
            for _ in range(60):
                mid = (lo + hi) / 2
                if outgoing(allocate(mid)) > cap:
                    lo = mid
                else:
                    hi = mid
            allocation = allocate(hi)
        flows[:, j] = old.new_tensor(allocation)
        budgets.append(cap / n)
        initial.append(before / n)
    return flows, budgets, initial, margin


def test_active_and_inactive_sources_match_direct_constrained_softmax():
    old = torch.tensor([[.98, .02], [.9, .1], [.08, .92], [.3, .7]], dtype=torch.float64)
    proposal = old.new_tensor([[0, .1, .9], [.02, .03, .95], [.01, .98, .01], [.1, .89, .01]])
    direct, budget, initial, margin = _dense_reference(old, proposal)
    target, stats = region_targets(old, proposal.requires_grad_())
    assert not target.requires_grad
    assert initial[0] > budget[0] and initial[1] < budget[1]
    torch.testing.assert_close(target, direct.sum(1), rtol=1e-10, atol=1e-12)
    report = json.loads(json.dumps(stats, allow_nan=False))
    torch.testing.assert_close(old.new_tensor(report['flows']), direct.mean(0), rtol=1e-10, atol=1e-12)
    assert report['budget'] == pytest.approx(budget)
    assert report['unconstrained_outgoing'] == pytest.approx(initial)
    assert report['outgoing'] == pytest.approx([budget[0], initial[1]])
    assert report['margin'] == pytest.approx(margin)


def test_zero_cap_stays_exactly_even_with_opposed_proposal_and_unused_source():
    old = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
    proposal = torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 1.]])
    target, stats = region_targets(old, proposal)
    assert torch.equal(target[:, :-1], old)
    assert not target[:, -1].any()
    assert stats['budget'] == stats['outgoing'] == [0., 0., 0.]
    assert stats['unconstrained_outgoing'][0] > 0
    assert stats['unconstrained_outgoing'][1] > 0
    assert stats['flows'] == [[.5, 0., 0., 0.], [0., .5, 0., 0.], [0., 0., 0., 0.]]


def test_no_anchor_mixing_or_destination_quota_for_tied_old_experts():
    old = torch.tensor([[.5, .5, 0.], [.5, .5, 0.]])
    # Destinations with no old supply, including the new expert, can receive mass.
    proposal = torch.tensor([[.01, .01, .95, .03], [.01, .01, .01, .97]])
    target, stats = region_targets(old, proposal)
    torch.testing.assert_close(target, proposal)
    assert stats['flows'][2] == [0., 0., 0., 0.]
    changed = proposal.clone()
    changed[0] = torch.tensor([.13, .57, .19, .11])
    revised, _ = region_targets(old, changed)
    torch.testing.assert_close(revised[1], target[1])
    torch.testing.assert_close(revised[0], changed[0])


def test_single_old_expert_has_no_competition_margin():
    old = torch.ones((3, 1), dtype=torch.float16)
    proposal = torch.tensor([[.2, .8], [.77, .23], [.01, .99]])
    target, stats = region_targets(old, proposal)
    torch.testing.assert_close(target, proposal)
    assert stats['margin'] == [0., 0., 0.]
    assert stats['budget'] == [1.]
    assert stats['outgoing'] == pytest.approx([proposal[:, 1].mean().item()])


@pytest.mark.parametrize('old, proposal', [
    ([[1.]], torch.tensor([[.5, .5]])),
    (torch.ones(2), torch.ones(2, 2) / 2),
    (torch.ones(1, 1, dtype=torch.long), torch.tensor([[.5, .5]])),
    (torch.ones(1, 1), torch.ones(1, 2, dtype=torch.complex64) / 2),
    (torch.ones(0, 1), torch.ones(0, 2)),
    (torch.empty(1, 0), torch.ones(1, 1)),
    (torch.ones(2, 1), torch.tensor([[.5, .5]])),
    (torch.ones(1, 1), torch.tensor([[.2, .3, .5]])),
    (torch.ones(1, 1), torch.tensor([[.2, .6]])),
    (torch.tensor([[.4, .4]]), torch.tensor([[.2, .3, .5]])),
    (torch.ones(1, 1), torch.tensor([[1.01, -.01]])),
    (torch.tensor([[float('nan')]]), torch.tensor([[.5, .5]])),
    (torch.ones(1, 1), torch.tensor([[float('inf'), .5]])),
    (torch.ones(1, 1), torch.empty(1, 2, device='meta')),
])
def test_rejects_malformed_probabilities(old, proposal):
    with pytest.raises(ValueError):
        region_targets(old, proposal)
