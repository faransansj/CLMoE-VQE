"""Paired, chronological gain fits and label-free, donor-budgeted action selection."""
import json

import pytest
import torch

from ours_core.region_gain import GainRidge, budget_prices, predict, select


def _reference_design(features, prob):
    # Only two feature coordinates are active in the fixture. Build the other
    # covariates explicitly, independently of the batched policy implementation.
    rows = []
    for feature, gate in zip(features.tolist(), prob.tolist()):
        i, j = sorted(range(len(gate)), key=lambda e: -gate[e])[:2]
        total = gate[i] + gate[j]
        rows.append([feature[0], feature[-1]] + gate + [0.] * (8 - len(gate))
                    + [float(e == i) for e in range(8)] + [float(e == j) for e in range(8)]
                    + [gate[i] / total, gate[j] / total, 1.])
    return torch.tensor(rows, dtype=torch.float64)


def test_chronological_fit_matches_joint_paired_solve_without_validation_updates():
    thread_count = torch.get_num_threads()
    try:
        # The native ridge is 2843-wide, but each task fixture has just a few rows.
        torch.set_num_threads(min(thread_count, 2))
        model = GainRidge('cpu')
        with pytest.raises(ValueError, match='without training'):
            model.fit()
        f = torch.zeros(5, 2816)
        f[:, 0] = torch.tensor([1, -1, 4, 0, 2])
        f[:, -1] = torch.tensor([0, 2, 1, -1, 3])
        p1 = torch.tensor([[.75, .25], [.5, .5]])
        p2 = torch.tensor([[.125, .25, .625], [.25, .375, .375], [.75, .125, .125]])
        scores = torch.tensor([[.75, 1., .25, .75], [.5, .75, 0., .5],
                               [0., 0., 1., .5], [.25, .5, .75, .125], [.75, .25, .5, .75]])
        model.observe(f[:2], p1, scores[:2])
        old = model.fit()
        # A constant signed change is exactly the unpenalized intercept, also on
        # unseen features/gates. Passing later validation features cannot train the ridge.
        old_expected = torch.tensor([[0., .25, -.5, 0.]], dtype=torch.float64).expand(3, -1)
        torch.testing.assert_close(predict(f[2:], p2, old), old_expected)
        model.observe(f[2:], p2, scores[2:])
        new = model.fit()
        torch.testing.assert_close(predict(f[2:], p2, old), old_expected)
        design = torch.cat((_reference_design(f[:2], p1), _reference_design(f[2:], p2)))
        y = scores.double()[:, 1:] - scores.double()[:, :1]
        penalty = torch.eye(design.size(1), dtype=torch.float64)
        penalty[-1, -1] = 0.
        expected = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
        assert new.shape == (2816 + 8 + 16 + 2 + 1, 3)
        active = torch.cat((new[:1], new[2815:]))
        torch.testing.assert_close(active, expected)
        assert not new[1:2815].count_nonzero()
        later = predict(f[2:], p2, new)
        assert not later[:, 0].count_nonzero()
        torch.testing.assert_close(later[:, 1:], design[2:] @ expected)
    finally:
        torch.set_num_threads(thread_count)


def test_action_order_stable_top_ids_and_exact_duplicates():
    prob = torch.tensor([[.5, .5, 0.], [0., 0., 1.], [.25, .5, .25],
                         [.25, .5, .25], [.25, .5, .25], [.25, .5, .25]])
    gains = torch.tensor([[0., .25, 2., .25], [0., 3., .5, .75], [0., 0., -1., 0.],
                          [0., .5, .5, .5], [0., 0., .75, .5], [0., 0., .5, .75]])
    assert select(prob, gains).tolist() == [1, 3, 0, 1, 2, 3]
    # Tied gate entries use the smaller ID as first/second. Price only donor 0;
    # the one-hot row's hard-second action moves from expert 2, not expert 0.
    assert select(prob, gains, torch.tensor([2., 0., 0.])).tolist() == [1, 3, 0, 0, 2, 3]


def test_budget_tie_rejects_entire_cutoff_group_and_never_reproposes():
    prob = torch.tensor([[.75, .25, 0.]] * 4 + [[.0625, .1875, .75]] * 2)
    gains = torch.tensor([[0., .2, .1, v] for v in (.9, .6, .6, .3)] + [[0., .25, .1, .125]] * 2)
    # First donor has room for exactly two moves, but the second and third
    # proposals tie. Rejected rows' hard-first alternative would be affordable.
    prices, stats = budget_prices(prob, gains)
    assert prices.dtype == torch.float64
    assert prices.tolist() == [float(gains[1, 3]) / .75, 0., 0.]
    assert select(prob, gains, prices).tolist() == [3, 0, 0, 0, 1, 1]
    assert stats['accepted'] == 3 and stats['rejected'] == 3
    assert stats['budget'] == pytest.approx([1.5 / 6, (.5 + .16) / 6, .64 / 6])
    assert stats['proposed_outflow'] == pytest.approx([3. / 6, .4 / 6, 0.])
    assert stats['actual_outflow'] == pytest.approx([.75 / 6, .4 / 6, 0.])
    json.dumps(stats, allow_nan=False)
    order = torch.tensor([4, 2, 3, 0, 5, 1])
    torch.testing.assert_close(budget_prices(prob[order], gains[order])[0], prices)


def test_price_uses_gain_per_mass_and_stops_at_first_overshoot():
    prob = torch.tensor([[.125, .875], [.875, .125], [.125, .875]])
    gains = torch.tensor([[0., .25, 0., 0.], [0., 0., 0., .75], [0., .0625, 0., 0.]])
    # All three donate from 0. The largest gain overshoots its budget, but
    # has lower density than the first row. The cheaper last row could still
    # fit after skipping the overshoot; a single price correctly rejects it.
    price, stats = budget_prices(prob, gains)
    assert select(prob, gains, price).tolist() == [1, 0, 0]
    assert price.tolist() == [.75 / .875, 0.]
    assert stats['budget'][0] == pytest.approx((.03125 + .21875 + .03125) / 3)
    assert stats['actual_outflow'][0] == pytest.approx(.125 / 3)


def test_exactly_feasible_equal_move_and_singleton():
    # First donor has total budget 2*.75*.5=.75. A hard-second move fits
    # exactly; the other anchor chooses keep and consumes none of the budget.
    prob = torch.tensor([[.75, .25], [.75, .25]])
    gains = torch.tensor([[0., .25, .25, .5], [0., 0., 0., 0.]])
    prices, stats = budget_prices(prob, gains)
    assert prices.tolist() == [0., 0.]
    assert stats['accepted'] == 1 and stats['rejected'] == 0
    assert stats['actual_outflow'] == [.375, 0.]
    # Equal mixture, unlike hard second, transfers only half the top-two gap.
    equal = torch.tensor([[0., 0., .5, 0.], [0., 0., 0., 0.]])
    assert budget_prices(prob, equal)[1]['actual_outflow'] == [.125, 0.]
    singleton = torch.ones(2, 1)
    price, stats = budget_prices(singleton, gains)
    assert select(singleton, gains, price).tolist() == [0, 0]
    assert price.tolist() == stats['actual_outflow'] == [0.]
    assert stats['accepted'] == stats['rejected'] == 0


@pytest.mark.parametrize('prob', [[[0., 0.]], [[-.1, 1.1]], [[float('nan'), .5]], [[.3, .3]],
                                  [[1 / 9] * 9]])
def test_invalid_gate_cannot_define_budget_or_action(prob):
    with pytest.raises(ValueError):
        budget_prices(torch.tensor(prob), torch.zeros(1, 4))
