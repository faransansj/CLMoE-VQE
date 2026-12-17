"""Ordered motion-token residual and its independent visual-bank lifecycle."""
import copy
import unittest

import torch
from torch.nn import functional as F

from ours_vlt5.src.come_vlt5 import _TemporalResidual, attach_come, temporal_parameters
from test_come_lora import TinyT5, TinyVisual


class _OrderedVisual(TinyVisual):
    def forward(self, feats, boxes, order):
        x = super().forward(feats, boxes) + self.obj_order_embedding(order)
        return F.layer_norm(x, (x.size(-1),))


@torch.no_grad()
def _select_first(module):
    # All queries score the first token 1 and the others 0 (scale = 1/sqrt(64)).
    for p in module.parameters():
        p.zero_()
    module.down.weight[0, 0] = 1.
    module.position[:, 1] = 1.
    module.position[0, 2] = 1.
    q, k, v = module.qkv.weight.chunk(3)
    q[0, 1], k[0, 2], v[0, 0] = 8., 1., 1.
    module.up.weight[0, 0] = 1.


def _expected(x, gain=1.):
    logits = x.new_zeros(16)
    logits[0] = 1.
    y = x.clone()
    y[:, :, 0] += gain * (x[:, :, 0] @ logits.softmax(0)).unsqueeze(1)
    return y


class TemporalTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(53)

    def test_identity_and_first_gradient_in_autocast_without_changing_rng(self):
        rng = torch.get_rng_state()
        layer = _TemporalResidual(7)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        x = torch.randn(2, 16, 7, dtype=torch.bfloat16)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            y = layer(x)
        torch.testing.assert_close(y, x, rtol=0., atol=0.)
        y.float().square().sum().backward()
        self.assertEqual(layer.up.weight.grad.dtype, torch.float32)
        self.assertGreater(layer.up.weight.grad.norm().item(), 0.)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), temporal_parameters(7))
        with self.assertRaisesRegex(ValueError, '16 ordered'):
            layer(x[:, :-1])

    def test_attention_carries_position_specific_values_across_frames_not_videos(self):
        layer = _TemporalResidual(7)
        _select_first(layer)
        x = torch.randn(2, 16, 7)
        torch.testing.assert_close(layer(x), _expected(x))
        changed = x.clone()
        changed[0, [0, 1]] = x[0, [1, 0]]
        y = layer(changed)
        torch.testing.assert_close(y, _expected(changed))
        self.assertNotEqual(y[0, -1, 0].item(), layer(x)[0, -1, 0].item())

    def test_means_warm_copy_mixed_normalized_experts_and_strict_reload(self):
        from ours_vlt5.src.come_trainer import GroupMean
        model = TinyT5()
        model.encoder.visual_embedding = _OrderedVisual(model.shared)
        fresh = copy.deepcopy(model)
        kwargs = dict(allow_tiny=True, answer_head=True, temporal=True)
        bank = attach_come(model, 'S0-1', **kwargs)
        visual = model.encoder.visual_embedding
        feats, boxes = torch.randn(3, 16, 5), torch.randn(3, 16, 4)
        order = torch.randint(0, 16, (3, 16))
        args = (feats, boxes, order)
        native = visual(*args).detach()
        bank.add_expert()
        torch.testing.assert_close(visual(*args), native, rtol=0., atol=0.)
        temporal = bank.modules['temporal']
        _select_first(temporal[0])
        mean = GroupMean()
        for endpoint in range(1, 6):
            with torch.no_grad():
                temporal[0].up.weight[0, 0] = endpoint
            mean.include(model)
        mean.install(model, keep_endpoint=True)
        mean.expand(bank, 8)
        torch.testing.assert_close(visual(*args), _expected(native, 5.))
        self.assertTrue(all(not p.requires_grad for p in temporal[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in temporal[1].parameters()))
        with torch.no_grad():
            temporal[1].position[:, 2].neg_()
            bank.modules['feat_embedding'][1].bias[0].add_(1.3)
        second = visual(*args).detach()
        bank.set_active(0)
        first = visual(*args).detach()
        torch.testing.assert_close(first, _expected(native, 3.))
        ids = torch.tensor([[1, 0], [0, 1], [1, 0]])
        weights = torch.tensor([[.3, .7], [1., 0.], [.9, .1]])
        bank.set_mixture(ids, weights)
        w = torch.tensor([.3, 0., .9])[:, None, None]
        mixed = (1. - w) * first + w * second
        torch.testing.assert_close(visual(*args), mixed)
        restored = attach_come(fresh, 'S0-1', **kwargs)
        state = bank.bank_state_dict()
        restored.load_bank_state_dict(state)
        restored.set_mixture(ids, weights)
        torch.testing.assert_close(fresh.encoder.visual_embedding(*args), mixed)
        del state['visual']['temporal.0.position']
        with self.assertRaisesRegex(RuntimeError, 'temporal.0.position'):
            restored.load_bank_state_dict(state)


if __name__ == '__main__':
    unittest.main()
