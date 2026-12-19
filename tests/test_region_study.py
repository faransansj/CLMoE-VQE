"""Old anchor probabilities must come from the deployed prefix, not a truncated trace."""
from types import SimpleNamespace

import pytest
import torch

from ours_core.router import RidgeRouter
from ours_vlt5.src.adaptive_come import UtilityRouter
from scripts.stage0_come.region_study import _anchor_targets, _movement


def _router(n):
    ridge = RidgeRouter(2816, 62, seed=10)
    for i in range(n):
        ridge.observe(torch.eye(2, 2816).roll(i, dims=1), i)
    ridge.fit(n, 'cpu')
    utility = UtilityRouter()
    with torch.no_grad():
        utility.head.weight.zero_()
        utility.head.bias[-1] = -10
        utility.head.bias[n - 1] = 2
    return SimpleNamespace(utility=utility, router=ridge)


def test_full_previous_probabilities_survive_new_proposal_and_memory_alignment():
    student, proposal = _router(3), _router(4)
    features, old, candidate, target, _ = _anchor_targets('region-ot', student, proposal)
    assert features.shape == (6, 2816)
    assert (old[:, :3] > 0).all() and (old[:, 3] == 0).all()
    assert (old.argmax(1) == 2).all() and (candidate.argmax(1) == 3).all()
    assert ((target[:, 3] > 0) & (target[:, 3] < candidate[:, 3])).all()
    assert not target.requires_grad
    _, _, _, control, _ = _anchor_targets('region-kl', student, proposal)
    torch.testing.assert_close(control, old)
    proposal.router.memory[0][0][0, 0] += 1
    with pytest.raises(ValueError, match='anchors'):
        _anchor_targets('region-ot', student, proposal)


def test_equal_marginals_do_not_hide_swapped_anchor_assignments():
    old = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    actual = old.flip(0)
    stats = _movement(old, actual, old, actual)
    assert stats['student']['min_outgoing'] == [.5, .5]
    assert stats['student']['top1_changed'] == 2
    assert stats['target_student_tv'] == 1.
