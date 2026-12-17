"""CPU behavioral contracts for Stage 0 (small real T5 blocks; no pretrained files)."""
import copy
import io
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from ours_core.come_lora import CoMEBank, ConsolidatedLoRALinear, ResidualLoRALinear
from ours_core.router import RidgeRouter
from ours_vlt5.src.come_vlt5 import attach_come, come_routed_test_step, embedding_router_features


class TinyVisual(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.feat_embedding = nn.Linear(5, shared.embedding_dim)
        self.absolute_vis_pos_embedding = nn.Linear(4, shared.embedding_dim)
        self.obj_order_embedding = shared

    def forward(self, feats, boxes):
        return self.feat_embedding(feats) + self.absolute_vis_pos_embedding(boxes)


def TinyT5(width=8, depth=1):
    # Torch-only environments still exercise the projection algebra. The pinned
    # Protocol-A environment runs the additional real T5 forward/generation tests.
    try:
        from transformers import T5Config, T5ForConditionalGeneration
    except ModuleNotFoundError as exc:
        if exc.name == 'transformers':
            raise unittest.SkipTest('native T5 integration needs the Protocol-A transformers runtime') from exc
        raise

    class Model(T5ForConditionalGeneration):
        def test_step(self, batch, **kwargs):
            self.generate_calls += 1
            tokens = self.generate(input_ids=batch['input_ids'], **kwargs)
            return {'token_ids': tokens, 'pred_ans': [str(row) for row in tokens.tolist()]}

    config = T5Config(vocab_size=16, d_model=width, d_ff=16, d_kv=4, num_heads=2,
                      num_layers=depth, num_decoder_layers=depth, dropout_rate=0., decoder_start_token_id=0)
    model = Model(config)
    model.encoder.visual_embedding = TinyVisual(model.shared)
    model.generate_calls = 0
    return model


class CoMETest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(10)

    def test_conflict_recurrence_scales_factors_not_factor_means(self):
        trunk = ConsolidatedLoRALinear(nn.Linear(2, 2), rank=2, alpha=3, keep_factors=True)
        w0 = trunk.base.weight.detach().clone()
        expected = torch.zeros_like(w0)
        for task, matrix in enumerate(([[1., 0.], [0., 0.]], [[-1., 2.], [0., 0.]], [[1., 1.], [0., 1.]])):
            trunk.begin_task()
            self.assertTrue(torch.equal(trunk.B[0], torch.zeros_like(trunk.B[0])))
            with torch.no_grad():
                trunk.A[0].copy_(torch.eye(2))
                trunk.B[0].copy_(torch.tensor(matrix))
            u = torch.tensor(matrix) * 1.5
            before = expected.clone()
            dot = (before * u).sum()
            s = (dot / (before.norm() * u.norm() + 1e-12)).item()
            alpha = 1 if not task else .08 + .22 * max(0, s)
            update = u - dot / (before.square().sum() + 1e-12) * before if s < 0 else u
            expected += alpha * update
            row = trunk.consolidate()
            self.assertAlmostEqual(row['alpha'], alpha, places=6)
            self.assertAlmostEqual(row['s'], s, places=6)
            self.assertEqual(row['projected'], task == 1)
            if row['projected']:
                self.assertAlmostEqual(((trunk.accumulated - before) * before).sum().item(), 0., delta=1e-6)
            torch.testing.assert_close(trunk.accumulated, expected, rtol=0, atol=1e-6)
            torch.testing.assert_close(trunk.reconstruct_delta(), trunk.accumulated, rtol=0, atol=1e-6)
            self.assertTrue(torch.equal(w0, trunk.base.weight))
        torch.testing.assert_close(trunk(torch.eye(2)), F.linear(torch.eye(2), w0 + expected, trunk.base.bias))

    def test_zero_first_displacement_does_not_reapply_task_zero_weight(self):
        layer = ConsolidatedLoRALinear(nn.Linear(1, 1), rank=1, alpha=1.)
        layer.begin_task()
        layer.consolidate()
        layer.begin_task()
        with torch.no_grad():
            layer.A[0].fill_(1.)
            layer.B[0].fill_(2.)
        self.assertEqual(layer.consolidate()['alpha'], .08)
        self.assertAlmostEqual(layer.accumulated.item(), .16, places=6)

    def test_independent_arms_warm_visual_and_lora_freeze(self):
        x = torch.ones(2, 5)
        pos = torch.ones(2, 4)
        for arm in ('S0-0', 'S0-1', 'S0-2'):
            with self.subTest(arm=arm):
                model = TinyT5(depth=12)
                bank = attach_come(model, arm, rank=2, allow_tiny=True)
                bank.add_expert()
                self.assertEqual(len(bank.residual), 84 if arm == 'S0-0' else 132)
                self.assertFalse(bank.trunk)
                n = sum(p.numel() for p in bank.trainable_parameters())
                self.assertFalse(model.shared.weight.requires_grad)
                visual = model.encoder.visual_embedding
                visual(x, pos).sum().backward()
                torch.optim.SGD(bank.trainable_parameters(), lr=.1).step()
                p = next(iter(bank.residual.values()))
                with torch.no_grad():
                    p.B[0].fill_(1.)
                first = visual(x, pos).detach().clone()
                bank.add_expert()
                self.assertTrue(torch.equal(first, visual(x, pos)))
                self.assertTrue(torch.equal(p.B[0], p.B[1]))
                self.assertNotEqual(p.B[0].data_ptr(), p.B[1].data_ptr())
                self.assertFalse(p.B[0].requires_grad)
                self.assertIsNone(p.B[0].grad)
                m = sum(q.numel() for q in bank.trainable_parameters())
                if arm == 'S0-2':
                    self.assertEqual(n - m, sum(q.numel() for q in bank.visual.parameters()))
                    self.assertFalse(visual(x, pos).requires_grad)
                else:
                    self.assertEqual(n, m)
                    visual(x, pos).sum().backward()
                    torch.optim.SGD(bank.trainable_parameters(), lr=.1).step()
                    self.assertFalse(torch.equal(first, visual(x, pos)))
                    bank.set_active(0)
                    self.assertTrue(torch.equal(first, visual(x, pos)))
                self.assertEqual(bank.deployment_parameter_count(), n + m)

    def test_output_adapter_changes_vocabulary_scores_but_not_tied_embeddings(self):
        model = TinyT5()
        embedding = model.shared.weight.detach().clone()
        bank = attach_come(model, 'S0-1', rank=2, alpha=2, allow_tiny=True, answer_head=True)
        head = model.lm_head
        x = torch.ones(2, 1, 8)
        base = F.linear(x, embedding)
        bank.add_expert()
        torch.testing.assert_close(head(x), base)
        with torch.no_grad():
            head.A[0].fill_(1 / 8)
            head.B[0][4].fill_(.5)
        bank.add_expert()
        with torch.no_grad():
            head.B[1].zero_()
            head.B[1][7].fill_(1.)
        bank.set_mixture(torch.tensor([[0, 1], [1, 0]]), torch.tensor([[.6, .4], [.9, .1]]))
        expected = base.clone()
        expected[:, 0, 4] += torch.tensor([.6, .1])
        expected[:, 0, 7] += torch.tensor([.8, 1.8])
        torch.testing.assert_close(head(x), expected)
        F.cross_entropy(head(x)[:, 0], torch.tensor([4, 7])).backward()
        self.assertGreater(head.B[1].grad.norm(), 0.)
        self.assertIsNone(head.B[0].grad)
        self.assertIsNone(model.shared.weight.grad)
        self.assertIs(model.shared.weight, head.base.weight)
        torch.testing.assert_close(model.shared.weight, embedding, rtol=0, atol=0)

    def test_group_mean_preserves_endpoint_warm_starts_and_earlier_means(self):
        from ours_vlt5.src.come_trainer import GroupMean
        model = TinyT5()
        bank = attach_come(model, 'S0-1', rank=2, allow_tiny=True, answer_head=True)
        head = model.lm_head
        visual = bank.modules['feat_embedding']
        states, means = [], []
        for i in range(2):
            bank.add_expert()
            if i:
                self.assertTrue((head.B[i] == 5).all())
                self.assertTrue((visual[i].bias == -5).all())
            mean = GroupMean()
            for group in range(1, 6):
                with torch.no_grad():
                    head.A[i].fill_(group**2)
                    head.B[i].fill_(10*i + group)
                    visual[i].bias.fill_(-10*i - group)
                mean.include(model)
            states.append(bank.bank_state_dict())
            means.append(mean)
        bank.load_bank_state_dict(states[0])
        with self.assertRaisesRegex(ValueError, 'wrong task'):
            means[1].install(model)
        means[0].install(model)
        bank.load_bank_state_dict(states[1], append=True)
        means[1].install(model)
        for i in range(2):
            self.assertTrue((head.A[i] == 11).all())
            self.assertTrue((head.B[i] == 10*i + 3).all())
            self.assertTrue((visual[i].bias == -10*i - 3).all())
        restored = TinyT5()
        other = attach_come(restored, 'S0-1', rank=2, allow_tiny=True, answer_head=True)
        other.load_bank_state_dict(bank.bank_state_dict())
        self.assertTrue((restored.lm_head.B[0] == 3).all() and (restored.lm_head.B[1] == 13).all())

    def test_weighted_teacher_is_frozen_but_next_rank_inherits_endpoint(self):
        from ours_vlt5.src.come_trainer import GroupMean
        model = TinyT5()
        bank = attach_come(model, 'S0-1', rank=2, allow_tiny=True, answer_head=True)
        bank.add_expert()
        head, visual = model.lm_head, bank.modules['feat_embedding']
        mean = GroupMean()
        for j, mass in enumerate([1., 2., 3., 4., 10.]):
            with torch.no_grad():
                head.B[0].fill_(j)
                visual[0].bias.fill_(-j)
            mean.include(model, mass)
        mean.install(model, keep_endpoint=True)
        mean.expand(bank, 4)
        torch.testing.assert_close(head.B[0], torch.full_like(head.B[0], 3.))
        torch.testing.assert_close(visual[0].bias, torch.full_like(visual[0].bias, -3.))
        self.assertFalse(head.B[0].requires_grad or visual[0].bias.requires_grad)
        self.assertTrue((head.B[1][:, :2] == 4).all() and (head.B[1][:, 2:] == 0).all())
        self.assertTrue((visual[1].bias == -4).all())
        with torch.no_grad():
            head.B[1].zero_()
        self.assertTrue((head.B[0] == 3).all())

    def test_layer_router_uses_last_decoder_gate_for_answer_residual(self):
        model = TinyT5()
        bank = attach_come(model, 'S0-1', rank=2, alpha=2, allow_tiny=True, answer_head=True)
        head = model.lm_head
        bank.add_expert()
        bank.add_expert()
        with torch.no_grad():
            head.A[1].fill_(1/8)
            head.B[1].fill_(.5)
        ids = torch.tensor([[0, 1]])
        bank.set_mixture(ids, torch.tensor([[1., 0.]]), blocks=(ids.expand(2, 1, 2),
                         torch.tensor([[[.8, .2]], [[.3, .7]]])))
        x = torch.ones(1, 1, 8)
        torch.testing.assert_close(head(x), head.base(x) + .7)

    def test_visual_merge_refit_router_invariance_and_deployment(self):
        model = TinyT5(width=768)
        bank = attach_come(model, 'S0-3', rank=2, allow_tiny=True, keep_factors=True)
        batch = {'input_ids': torch.tensor([[2, 3, 0], [5, 6, 7]]), 'vis_feats': torch.ones(2, 1, 2048)}
        features = embedding_router_features(model, batch)
        visual = bank.visual['feat_embedding'].weight
        w0 = {k: p.base.weight.detach().clone() for k, p in bank.trunk.items()}
        for task in range(3):
            bank.add_expert()
            with torch.no_grad():
                for p in bank.trunk.values():
                    p.B[0].fill_(.01)
                visual.add_(1 if task < 2 else -1)
            visual.grad = torch.ones_like(visual)
            stats = bank.consolidate()
            self.assertTrue(torch.equal(features, embedding_router_features(model, batch)))
            self.assertTrue(all(torch.equal(w0[k], p.base.weight) for k, p in bank.trunk.items()))
            for p in bank.trunk.values():
                torch.testing.assert_close(p.reconstruct_delta(), p.accumulated, rtol=0, atol=1e-6)
            row = stats['encoder.visual_embedding.feat_embedding.weight']
            if task == 0:
                anchor = visual.detach().clone()
                self.assertEqual(row['alpha'], 1.)
                continue
            # Only post-task-zero visual displacement participates in projection.
            self.assertEqual(row['projected'], task == 2)
            torch.testing.assert_close(visual, anchor + .08, rtol=0, atol=1e-6)
            shared = list(bank.visual.parameters()) + [v for p in bank.trunk.values() for v in p.parameters()]
            values = [v.detach().clone() for v in shared]
            residual = next(iter(bank.residual.values())).B[task]
            initial = residual.detach().clone()
            # A genuine decoder backward/optimizer step after consolidation must affect only the newest residual.
            optimizer = torch.optim.AdamW(bank.trainable_parameters(), lr=.01)
            optimizer.zero_grad(set_to_none=True)
            model(input_ids=batch['input_ids'], labels=batch['input_ids']).loss.backward()
            optimizer.step()
            self.assertTrue(all(v.grad is None and torch.equal(v, old) for v, old in zip(shared, values)))
            self.assertFalse(torch.equal(residual, initial))
        reference = model(input_ids=batch['input_ids'], labels=batch['input_ids']).logits.detach()
        count = bank.deployment_parameter_count()
        bank.merge_for_deployment()
        self.assertTrue(torch.equal(reference, model(input_ids=batch['input_ids'], labels=batch['input_ids']).logits))
        self.assertTrue(torch.equal(features, embedding_router_features(model, batch)))
        self.assertEqual(bank.deployment_parameter_count(), count)
        with self.assertRaises(RuntimeError):
            bank.add_expert()

    def test_strict_stage_replacement_and_resume(self):
        for arm in ('S0-0', 'S0-1', 'S0-2', 'S0-3'):
            with self.subTest(arm=arm):
                base = TinyT5()
                model, restored = copy.deepcopy(base), base
                src = attach_come(model, arm, rank=2, allow_tiny=True)
                dst = attach_come(restored, 'S0-4' if arm == 'S0-3' else arm, rank=2, allow_tiny=True)
                states, outputs = [], []
                tokens = torch.tensor([[2, 3, 4]])
                for task in range(2):
                    src.add_expert()
                    with torch.no_grad():
                        for p in src.projections.values():
                            p.B[-1].fill_(.1 + task)
                    if src.trunk:
                        src.consolidate()
                    buffer = io.BytesIO()
                    torch.save(src.bank_state_dict(), buffer)
                    buffer.seek(0)
                    states.append(torch.load(buffer, map_location='cpu', weights_only=True))
                    outputs.append(model(input_ids=tokens, labels=tokens).logits.detach())
                for stage in (1, 0, 1):
                    rng = torch.get_rng_state()
                    dst.load_bank_state_dict(states[stage])
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertEqual(dst.num_experts, stage + 1)
                    self.assertTrue(torch.equal(outputs[stage], restored(input_ids=tokens, labels=tokens).logits))
                if dst.eval_only:
                    with self.assertRaises(RuntimeError):
                        dst.add_expert()
                with self.assertRaises(RuntimeError):
                    dst.load_bank_state_dict({**states[-1], 'trunk': {'unexpected.weight': {}}})
                with self.assertRaises(RuntimeError):
                    dst.load_bank_state_dict({**states[-1], 'residual': {}})

    def test_ffn_bank_routes_visual_and_encoder_per_question_with_frozen_parameters(self):
        model = TinyT5()
        bank = attach_come(model, 'S0-1', rank=2, allow_tiny=True)
        visual = model.encoder.visual_embedding
        ffn = model.encoder.block[0].layer[1].DenseReluDense.wi
        feats, boxes = torch.randn(3, 2, 5), torch.randn(3, 2, 4)
        inputs = torch.randn(3, 2, 8)
        expected_vis, expected_ffn = [], []
        for i in range(3):
            bank.add_expert()
            with torch.no_grad():
                bank.modules['feat_embedding'][i].bias.add_(i)
                ffn.B[i].fill_(i)
                expected_vis.append(visual(feats, boxes))
                expected_ffn.append(ffn(inputs))
        model.requires_grad_(False)
        ids = torch.tensor([[2, 0], [1, 2], [0, 1]])
        weights = torch.tensor([[.8, .2], [.7, .3], [.6, .4]], requires_grad=True)
        bank.set_mixture(ids, weights)
        visual_out, ffn_out = visual(feats, boxes), ffn(inputs)
        for outputs, expected in ((visual_out, expected_vis), (ffn_out, expected_ffn)):
            for row in range(3):
                reference = sum(expected[j][row] * w for j, w in zip(ids[row], weights[row]))
                torch.testing.assert_close(outputs[row], reference, atol=2e-6, rtol=1e-5)
            grad = torch.autograd.grad(outputs.sum(), weights, retain_graph=True)[0]
            self.assertTrue((grad[:, 0] != grad[:, 1]).all())
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        bank.set_active(1)
        torch.testing.assert_close(visual(feats, boxes), expected_vis[1])

    def test_chronological_import_preserves_refitted_private_and_shared_branches(self):
        source = attach_come(TinyT5(), 'S0-1', rank=2, allow_tiny=True)
        model = TinyT5()
        bank = attach_come(model, 'S0-1', rank=2, alpha=16, allow_tiny=True)
        shared = bank.attach_shared_ffn()
        source.add_expert()
        bank.load_bank_state_dict(source.bank_state_dict(), append=True)
        wi = model.encoder.block[0].layer[1].DenseReluDense.wi
        x = torch.ones(1, 2, 8)
        with torch.no_grad():
            wi.B[0].fill_(2.)
            bank.modules['feat_embedding'][0].bias.fill_(3.)
            wi.shared[0].weight.fill_(1 / 8)
            wi.shared[1].weight.fill_(.5)
        source.add_expert()
        state = source.bank_state_dict()
        bank.load_bank_state_dict(state, append=True)
        self.assertTrue(torch.all(wi.B[0] == 2.) and torch.all(wi.B[1] == 0.))
        self.assertTrue(torch.all(bank.modules['feat_embedding'][0].bias == 3.))
        self.assertFalse(wi.B[0].requires_grad)
        self.assertTrue(wi.B[1].requires_grad)
        torch.testing.assert_close(wi(x), wi.base(x) + 8.)
        bank.set_mixture(torch.tensor([[0, 1]]), torch.tensor([[.4, .6]]))
        mixed = wi(x)
        expected = wi.base(x) + 8. + .4 * 8. * F.linear(F.linear(x, wi.A[0]), wi.B[0])
        torch.testing.assert_close(mixed, expected)
        mixed.sum().backward()
        self.assertGreater(sum(p.grad.abs().sum() for p in shared.parameters() if p.grad is not None), 0)
        self.assertIsNone(wi.B[0].grad)
        with self.assertRaisesRegex(RuntimeError, 'chronological'):
            bank.load_bank_state_dict(state, append=True)

    def test_expert_overlap_matches_dense_cosine_and_gradient(self):
        from ours_vlt5.src.adaptive_come import _expert_diversity
        module = nn.Module()
        module.ffn = ResidualLoRALinear(nn.Linear(4, 6), rank=2)
        bank = CoMEBank(module, 'S0-1', {'ffn': module.ffn}, nn.ModuleDict())
        gen = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for i in range(3):
                bank.add_expert()
                module.ffn.A[i].normal_(generator=gen)
                module.ffn.B[i].normal_(generator=gen)
        dense = torch.stack([(b @ a).flatten() for a, b in zip(module.ffn.A, module.ffn.B)])
        expected = F.cosine_similarity(dense[:-1], dense[-1]).square().mean()
        actual = _expert_diversity(bank)
        torch.testing.assert_close(actual, expected)
        for p in (module.ffn.A[-1], module.ffn.B[-1]):
            torch.testing.assert_close(torch.autograd.grad(actual, p, retain_graph=True)[0],
                                       torch.autograd.grad(expected, p, retain_graph=True)[0])

    def test_depth_routing_and_sparse_beam_expansion(self):
        from ours_vlt5.src.adaptive_come import _block_routes
        model = TinyT5(depth=2)
        bank = attach_come(model, 'S0-1', rank=1, alpha=1, allow_tiny=True)
        encoder = model.encoder.block[0].layer[0].SelfAttention.q
        decoder = model.decoder.block[1].layer[1].EncDecAttention.q
        with torch.no_grad():
            for i in range(2):
                bank.add_expert()
                for layer in (encoder, decoder):
                    layer.base.weight.zero_()
                    layer.A[i].fill_(1 / 8)
                    layer.B[i].fill_(i + 1.)
        task = torch.eye(2)
        blocks = _block_routes(task, 1 - task, torch.full((2, 1), .5), 4)
        ids = torch.tensor([[0, 1], [1, 0]])
        w = torch.tensor([[1., 0.], [.6, .4]])
        bank.set_mixture(ids, w, blocks=blocks)
        inputs = torch.ones(2, 1, 8)
        torch.testing.assert_close(encoder(inputs)[:, 0, 0], torch.tensor([4/3, 5/3]))
        beams = inputs.repeat_interleave(3, dim=0)
        torch.testing.assert_close(decoder(beams)[:, 0, 0], torch.tensor([5/3, 4/3]).repeat_interleave(3))
        bank.set_mixture(ids, w)
        with torch.no_grad():
            decoder.A[1].fill_(float('nan'))
        # Question zero has no active expert 1, even after beam expansion.
        torch.testing.assert_close(decoder(beams)[:3, 0, 0], torch.ones(3))

    def test_soft_top_two_weight_space_manual_loop(self):
        model = nn.Module()
        model.cross = ResidualLoRALinear(nn.Linear(8, 4), rank=2, alpha=4)
        bank = CoMEBank(model, 'S0-3', {'cross': model.cross}, nn.ModuleDict())
        for task in range(3):
            bank.add_expert()
            with torch.no_grad():
                model.cross.A[-1].fill_(.05 * (task + 1))
                model.cross.B[-1].fill_(.02 * (task + 1))
        ids = torch.tensor([[0, 2], [1, 2], [2, 0]])
        weights = torch.tensor([[.5, .5], [.25, .75], [.8, .2]])
        bank.set_mixture(ids, weights)
        layer = next(iter(bank.residual.values()))
        x = torch.randn(6, 4, layer.base.in_features)  # Two contiguous beams for each source question.
        expected = layer.base(x)
        for i, xi in enumerate(x):
            for expert, w in zip(ids[i // 2], weights[i // 2]):
                expected[i] += (layer.alpha / layer.rank) * w * F.linear(F.linear(xi, layer.A[expert]), layer.B[expert])
        torch.testing.assert_close(layer(x), expected, atol=2e-6, rtol=1e-5)

    def test_soft_router_calls_native_beam_generation_once(self):
        model = TinyT5(width=768)
        bank = attach_come(model, 'S0-3', rank=2, alpha=4, allow_tiny=True)
        for _ in range(3):
            bank.add_expert()
            bank.consolidate()
        bank.set_active(1)
        batch = {'input_ids': torch.tensor([[2, 0], [4, 5], [2, 3]]), 'vis_feats': torch.randn(3, 1, 2048)}
        features = embedding_router_features(model, batch)
        router = RidgeRouter(2816, 1, seed=10)
        for task in range(3):
            router.observe(features[task:task + 1], task)
        router.fit(3, 'cpu')
        with torch.no_grad():
            scores = (features - router.center) @ router.weight + router.prior
            expected_ids = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        out = come_routed_test_step(model, bank, router, batch, top_k=2, tau=.3, num_beams=2, max_new_tokens=2)
        self.assertTrue(torch.equal(out['expert_ids'], expected_ids))
        self.assertEqual(model.generate_calls, 1)
        self.assertEqual((len(out['pred_ans']), bank.mode, bank.active), (3, 'single', 1))


if __name__ == '__main__':
    unittest.main()
