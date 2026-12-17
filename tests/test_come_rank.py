"""CPU behavioral contracts for task-specific CoME residual ranks."""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from ours_core.come_lora import CoMEBank, ResidualLoRALinear


def _bank(arm='S0-1'):
    model = nn.Module()
    model.q = ResidualLoRALinear(nn.Linear(7, 5), rank=2, alpha=4)
    model.lm_head = ResidualLoRALinear(nn.Linear(7, 11, bias=False), rank=2, alpha=4)
    model.lm_head.init_stream = 9
    return CoMEBank(model, arm, {'q': model.q, 'lm_head': model.lm_head}, nn.ModuleDict())


class RankTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(53)

    def test_growth_then_warm_copy_and_constant_scale_under_beam_routing(self):
        bank = _bank()
        bank.add_expert(rank=1)
        with torch.no_grad():
            for p in bank.residual.values():
                p.B[0].normal_()
        bank.add_expert(rank=4)
        for p in bank.residual.values():
            self.assertEqual(p.A[1].shape, (4, 7))
            self.assertEqual(p.B[1].shape, (p.base.out_features, 4))
            self.assertTrue(torch.equal(p.A[1][:1], p.A[0]) and torch.equal(p.B[1][:, :1], p.B[0]))
            self.assertTrue(p.A[1][1:].norm(dim=1).gt(0).all())
            self.assertFalse(p.B[1][:, 1:].any())
            self.assertFalse(p.A[0].requires_grad or p.B[0].requires_grad)
            with torch.no_grad():
                p.B[1][:, 1:].normal_()
        bank.add_expert(rank=4)
        x = torch.randn(6, 2, 7)
        ids = torch.tensor([[0, 2], [1, 0]])
        weights = torch.tensor([[.25, .75], [1., 0.]])
        for p in bank.residual.values():
            for factors in (p.A, p.B):
                self.assertTrue(torch.equal(factors[2], factors[1]))
                self.assertNotEqual(factors[2].data_ptr(), factors[1].data_ptr())
                self.assertTrue(factors[2].requires_grad)
                self.assertFalse(factors[1].requires_grad)
            deltas = [F.linear(x, b @ a) * 2 for a, b in zip(p.A, p.B)]
            for i, delta in enumerate(deltas):
                bank.set_active(i)
                torch.testing.assert_close(p(x), p.base(x) + delta)
            bank.set_mixture(ids, weights)
            expected = torch.cat([.25 * deltas[0][:3] + .75 * deltas[2][:3], deltas[1][3:]])
            torch.testing.assert_close(p(x), p.base(x) + expected)

    def test_shrink_is_best_frobenius_approximation_even_under_autocast(self):
        bank = _bank()
        bank.add_expert(rank=6)
        with torch.no_grad():
            for p in bank.residual.values():
                p.B[0].normal_()
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            bank.add_expert()  # Explicit rank is per-task, not a new default.
        for p in bank.residual.values():
            self.assertEqual(p.A[1].shape, (2, 7))
            self.assertEqual(p.B[1].shape, (p.base.out_features, 2))
            u, s, vh = torch.linalg.svd(p.B[0] @ p.A[0], full_matrices=False)
            torch.testing.assert_close(p.B[1] @ p.A[1], (u[:, :2] * s[:2]) @ vh[:2], atol=8e-6, rtol=3e-5)
        bank.add_expert(rank=3)
        for p in bank.residual.values():
            self.assertTrue(torch.equal(p.A[2][:2], p.A[1]))
            self.assertTrue(torch.equal(p.B[2][:, :2], p.B[1]))
            self.assertFalse(p.B[2][:, 2:].any())

    def test_overcomplete_shrink_keeps_requested_storage_and_learnable_zero_update(self):
        bank = _bank()
        bank.add_expert(rank=10)
        bank.add_expert(rank=8)
        x = torch.eye(7)
        for p in bank.residual.values():
            self.assertEqual(p.A[-1].shape, (8, 7))
            self.assertEqual(p.B[-1].shape, (p.base.out_features, 8))
            torch.testing.assert_close(p(x), p.base(x), rtol=0, atol=0)
            grad = torch.autograd.grad(p(x).sum(), p.B[-1])[0]
            self.assertGreater(grad.norm().item(), 0.)

    def test_reload_replaces_different_trajectory_and_append_preserves_refit(self):
        source, dst = _bank(), _bank()
        stages = []
        for r in (2, 5, 1):
            source.add_expert(rank=r)
            with torch.no_grad():
                for p in source.residual.values():
                    p.B[-1].normal_()
            stages.append(source.bank_state_dict())
        self.assertEqual(stages[0]['version'], 1)
        self.assertNotIn('rank_overrides', stages[0])
        self.assertEqual(stages[2]['rank_overrides'], {1: 5, 2: 1})
        for r in (4, 1, 3, 2):
            dst.add_expert(rank=r)
        rng = torch.get_rng_state()
        for stage in (2, 0, 1):
            dst.load_bank_state_dict(stages[stage])
            for name, p in dst.residual.items():
                for kind in ('A', 'B'):
                    factors = getattr(p, kind)
                    self.assertEqual(len(factors), stage + 1)
                    for i, v in enumerate(factors):
                        self.assertTrue(torch.equal(v, stages[stage]['residual'][name][kind][str(i)]))
                        self.assertEqual(v.requires_grad, i == stage)
        with torch.no_grad():
            for p in dst.residual.values():
                p.B[0].fill_(5.)
        dst.load_bank_state_dict(stages[2], append=True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        dst.add_expert(rank=3)
        for name, p in dst.residual.items():
            self.assertTrue((p.B[0] == 5).all())
            self.assertTrue(torch.equal(p.B[2], stages[2]['residual'][name]['B']['2']))
            self.assertTrue(torch.equal(p.B[3][:, :1], p.B[2]))
            self.assertFalse(p.B[3][:, 1:].any())

    def test_rejects_bad_rank_metadata_and_broadcastable_factor_shapes(self):
        bank = _bank()
        for invalid in (0, -1, True, 2., '2'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bank.add_expert(rank=invalid)
        with self.assertRaisesRegex(ValueError, 'independent'):
            _bank('S0-2').add_expert(rank=2)
        bank.add_expert(rank=3)
        bank.add_expert()
        original = bank.bank_state_dict()
        for bad in ({}, {0: True}, {0: 0}, {0: 2.5}, {2: 3}, {'0': 3}, {False: 3}, {0: 4}):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                bank.load_bank_state_dict({**original, 'rank_overrides': bad})
        dst = _bank()
        dst.add_expert(rank=1)
        with self.assertRaisesRegex(RuntimeError, 'prefix rank'):
            dst.load_bank_state_dict(original, append=True)
        src = _bank()
        src.add_expert(rank=3)
        dst.load_bank_state_dict(src.bank_state_dict())
        for task in ('0', '1'):
            malformed = copy.deepcopy(original)
            # B[:1] broadcasts into (vocab, rank) in an unchecked copy_.
            malformed['residual']['lm_head']['B'][task] = malformed['residual']['lm_head']['B'][task][:1]
            with self.subTest(task=task), self.assertRaisesRegex(RuntimeError, 'shape'):
                dst.load_bank_state_dict(malformed, append=True)
        self.assertEqual(dst.num_experts, 1)


if __name__ == '__main__':
    unittest.main()
