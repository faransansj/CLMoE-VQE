"""Regression cases for calibrated scores and per-row temporal selection."""
import torch

from ours_core.router import RidgeRouter
from ours_vlt5.src.come_vlt5 import _SelectiveTemporal, attach_come
from ours_vlt5.src.expand_router import ExpandRouter
from test_come_lora import TinyT5


def _heads():
    vectors = torch.eye(4, 2816)
    ridge = RidgeRouter(2816, 2, seed=10)
    router = ExpandRouter('task')
    for i in range(2):
        ridge.observe(vectors[i * 2:i * 2 + 2], i)
        ridge.fit(i+1, 'cpu')
        router.expand(ridge)
    with torch.no_grad():
        router.heads['task'][0].copy_(vectors[0])
        router.heads['task'][1].copy_(vectors[1] * .05)
    router.requires_grad_(False)
    return vectors, ridge, router


def test_ridge_corrects_a_dominant_independent_head_without_ignoring_it():
    x, ridge, router = _heads()
    p, _ = router(x, ridge)
    assert p[1].argmax() == 1 and ridge.predict(x)[1] == 0
    router.calibrate(ridge, 'ridge')
    out, _ = router(x, ridge)
    raw = ((x - ridge.center) @ ridge.weight + ridge.prior) / .1
    torch.testing.assert_close(out, (raw + p).softmax(-1))
    assert out[1].argmax() == 0 and not torch.allclose(out, raw.softmax(-1))


def test_training_only_standardization_removes_scale_and_is_batch_invariant():
    x, ridge, router = _heads()
    router.calibrate(ridge, 'standardize')
    out, _ = router(x, ridge)
    # The two positively scaled directions should win symmetrically on their own rows.
    torch.testing.assert_close(out[0], out[1].flip(0))
    torch.testing.assert_close(out[2:], torch.full((2, 2), .5))
    alone, _ = router(x[:1], ridge)
    torch.testing.assert_close(alone, out[:1])
    assert out[0, 0] > .8
    # No variance at all for a constant score must not cause division by zero.
    for center in router.heads['task']:
        center.zero_()
    router.calibrate(ridge, 'standardize')
    torch.testing.assert_close(router(x, ridge)[0], torch.full((4, 2), .5))


def test_temporal_bypass_skips_inactive_examples_and_gate_has_training_gradient():
    module = _SelectiveTemporal(4)
    x = torch.ones(3, 16, 4)
    q = torch.eye(3, 4)
    with torch.no_grad():
        module.gate.weight[0, :3] = torch.tensor([-1., 1., -1.])
        module.up.weight.fill_(.1)
        module.down.weight.fill_(.1)
        module.qkv.weight.fill_(.1)
        module.position.zero_()
        seen = []
        hook = module.down.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
        y, active = module(x, q)
        assert active.tolist() == [False, True, False]
        torch.testing.assert_close(y[[0, 2]], x[[0, 2]])
        assert (y[1] > x[1]).all()
        torch.testing.assert_close(module(x, q[:1].expand(3, -1))[0], x)
        assert seen == [1]
        hook.remove()
    z, _ = module(x, q)
    torch.testing.assert_close(z, y)
    z.sum().backward()
    assert (module.gate.weight.grad[0, :3] > 0).all()


@torch.no_grad()
def test_question_padding_and_routed_temporal_mass_follow_original_batch_rows():
    model = TinyT5()
    bank = attach_come(model, 'S0-1', allow_tiny=True, answer_head=True, temporal=True, selective=True)
    for i in range(2):
        bank.add_expert()
        bank.modules['temporal'][i].gate.weight[0, 0] = (-1.) ** i
    model.shared.weight[:3, 0] = torch.tensor([99., -1., 1.])
    ids = torch.tensor([[1, 0, 0], [2, 2, 0], [2, 0, 0]])
    model.encoder(input_ids=ids)
    bank.set_mixture(torch.tensor([[1, 0], [0, 1], [1, 0]]), torch.tensor([[.7, .3], [.8, .2], [.6, .4]]))
    model.encoder.visual_embedding(torch.ones(3, 16, 5), torch.zeros(3, 16, 4))
    torch.testing.assert_close(bank.temporal_mass, torch.tensor([.7, .8, .4]))
