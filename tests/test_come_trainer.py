"""Stage-local train identity and group-stream regressions; no native/test assets needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from ours_core.come_lora import CoMEBank, ConsolidatedLoRALinear, ResidualLoRALinear
from ours_core.router import RidgeRouter
from ours_vlt5.src import adaptive_come
from ours_vlt5.src.come_trainer import ComeTrainer, NativeStream, _coverage
from scripts.stage0_come.router_gate import id_digest


class _Questions:
    def __init__(self, video, token):
        # Two annotations of one question. Only the first is eligible for router memory.
        self.data = [dict(video=video, qid=i, token=token) for i in range(63)]
        self.data.insert(1, dict(video=video, qid=0, token=3))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

    def collate_fn(self, rows):
        return dict(input_ids=torch.tensor([[r['token']] for r in rows]),
                    vis_feats=torch.zeros(len(rows), 1, 2048),
                    question_ids=[f"{r['video']}_{r['qid']}" for r in rows])


class StreamTests(unittest.TestCase):
    def test_only_sealed_training_ids_enter_each_seen_task_fit(self):
        stream = object.__new__(NativeStream)
        stream.args = SimpleNamespace(seed=10, num_workers=0)
        stream.tasks = ('CW', 'TN')
        stream.memory_ids = {t: [f'{i}_{q}' for q in reversed(range(62))] for i,t in enumerate(stream.tasks)}
        model = nn.Module()
        model.config = SimpleNamespace(pad_token_id=0)
        model.shared = nn.Embedding(4, 768)
        with torch.no_grad():
            model.shared.weight.zero_()
            for i in range(1, 4):
                model.shared.weight[i, i] = 1.
        trainer = ComeTrainer('S0-4', model, None, stream, None, 'base', 'gate')
        for i in range(2):
            data = _Questions(i, i+1)
            # Never use the unselected last row, even though it belongs to the current group.
            data.data[-1]['token'] = 3
            trainer.observe(data, i)
            self.assertEqual(trainer.router.num_experts, i+1)
            x = trainer.router.memory[i][0]
            self.assertEqual(x.shape, (62, 2816))
            self.assertTrue(torch.all(x[:, 2048+i+1] == 1))
            self.assertTrue(torch.all(x[:, 2051] == 0))
        restored = RidgeRouter.from_state_dict(trainer.router.state_dict())
        for i in range(2):
            self.assertEqual(restored.predict(trainer.router.memory[i][0][:1]).item(), i)
        wrong = _Questions(99, 1)
        with self.assertRaisesRegex(ValueError, 'sealed train memory'):
            trainer.observe(wrong, 0)

    def test_each_epoch_preserves_group_rows_even_with_duplicate_ids(self):
        stream = object.__new__(NativeStream)
        stream.args = SimpleNamespace(seed=10, num_workers=0)
        ds = _Questions(17, 1)
        indices = [0, 1, *range(3, 44)]
        loader = stream.loader(ds, indices, training=True)
        expected = [f"17_{ds.data[i]['qid']}" for i in indices]
        proof = dict(count=len(expected), ids_sha256=id_digest(expected))
        orders = []
        for epoch in (0, 1):
            loader.sampler.set_epoch(epoch)
            row = [qid for batch in loader for qid in batch['question_ids']]
            self.assertCountEqual(row, expected)
            orders.append(row)
        self.assertNotEqual(*orders)
        _coverage(expected, proof)
        with self.assertRaisesRegex(ValueError, 'population/order'):
            _coverage(list(dict.fromkeys(expected)), proof)

    def test_variable_k_cumulative_threshold_cap_ties_and_conditional_confidence(self):
        p = torch.tensor([[.8, .05, .05, .05, .05], [.1, .1, .2, .3, .3],
                          [.21, .2, .2, .2, .19], [.5, .3, .1, .05, .05], [.2]*5])
        ids, w = adaptive_come._variable_k(p, 'adaptive-k')
        self.assertEqual((w > 0).sum(1).tolist(), [1, 3, 4, 2, 4])
        self.assertEqual(ids[1, :3].tolist(), [3, 4, 2])
        torch.testing.assert_close(w[1], torch.tensor([.375, .375, .25, 0.]))
        torch.testing.assert_close(w.sum(1), torch.ones(5))
        p = torch.tensor([[.72, .08, .07, .07, .06], [.2]*5, [.07, .06, .72, .09, .06]])
        ids, w = adaptive_come._variable_k(p, 'confidence')
        self.assertEqual(ids.tolist(), [[0, 1], [0, 1], [2, 3]])
        torch.testing.assert_close(w, torch.tensor([[1., 0.], [.5, .5], [8/9, 1/9]]))
        for policy in ('adaptive-k', 'confidence'):
            ids, w = adaptive_come._variable_k(torch.ones(2, 1), policy)
            self.assertEqual(ids.tolist(), [[0], [0]])
            torch.testing.assert_close(w, torch.ones(2, 1))

    def test_learned_block_routes_start_global_then_receive_independent_gradients(self):
        ridge = RidgeRouter(2816, 62, seed=10)
        features = torch.eye(2, 2816)
        ridge.observe(features[:1], 0)
        ridge.fit(1, 'cpu')
        utility = adaptive_come.UtilityRouter(blocks=2)
        old, target = adaptive_come.snapshot_routes(utility, ridge)
        self.assertEqual(target.shape, (3, 1, 2))
        ridge.observe(features[1:], 1)
        ridge.fit(2, 'cpu')
        prob, _ = utility(features, ridge)
        base, _ = adaptive_come.UtilityRouter()(features, ridge)
        torch.testing.assert_close(prob, base.expand_as(prob))
        penalty = adaptive_come._kl(utility(old, ridge)[0], target)
        torch.testing.assert_close(penalty, -base[0, 0].log())
        _, _, (_, mass) = adaptive_come._routes(prob)
        (mass[0, 0, 0] - mass[1, 0, 0]).backward()
        grad = utility.offsets.weight.grad
        self.assertGreater(grad[0].norm(), 0.)
        torch.testing.assert_close(grad[0], -grad[1])
        with torch.no_grad():
            utility.offsets.bias.copy_(torch.tensor([-4., 4.]))
        _, gate = utility(features, ridge)
        self.assertTrue((gate[1] < gate[0]).all() and (gate[0] < gate[2]).all())

    def test_new_expert_cannot_steal_mass_without_a_stability_penalty(self):
        router = RidgeRouter(2816, 62, seed=10)
        utility = adaptive_come.UtilityRouter()
        x = torch.zeros(62, 2816)
        x[:, 0] = 1
        router.observe(x, 0)
        router.fit(1, 'cpu')
        old, target = adaptive_come.snapshot_routes(utility, router)
        router.observe(-x, 1)
        router.fit(2, 'cpu')
        with torch.no_grad():
            utility.head.weight.zero_()
            utility.head.bias[1] = 3.
        prob, _ = utility(old, router)
        penalty = adaptive_come._kl(prob, target)
        torch.testing.assert_close(penalty, -prob[:, 0].log().mean())
        penalty.backward()
        self.assertGreater(utility.head.bias.grad[1].item(), 0)
        self.assertEqual(utility.head.bias.grad[2:8].abs().sum().item(), 0)
        self.assertFalse(target.requires_grad)

    def test_mixed_answer_gradient_reaches_gate_and_only_new_adapter(self):
        router = RidgeRouter(2816, 62, seed=10)
        x = torch.zeros(2, 2816)
        x[:, 0] = 1
        for i in range(2):
            router.observe(x, i)
        router.fit(2, 'cpu')
        utility = adaptive_come.UtilityRouter()
        model = nn.Module()
        model.r = ResidualLoRALinear(nn.Linear(1, 1, bias=False), rank=1, alpha=1.)
        bank = CoMEBank(model, 'S0-3', {'r': model.r}, nn.ModuleDict())
        with torch.no_grad():
            model.r.base.weight.zero_()
            for i in range(2):
                bank.add_expert()
                model.r.A[i].fill_(1.)
                model.r.B[i].fill_(i + 1.)
            utility.head.bias[1] = 1.
            utility.head.bias[2:8] = 1e4
        prob, _ = utility(x, router)
        bank.set_mixture(*adaptive_come._top_two(prob))
        answer = model.r(torch.ones(2, 1, 1))
        torch.testing.assert_close(answer.flatten(), 1 + prob[:, 1])
        answer.sum().backward()
        self.assertIsNone(model.r.B[0].grad)
        self.assertGreater(model.r.B[1].grad.item(), 0)
        self.assertGreater(utility.head.bias.grad[1].item(), 0)
        self.assertLess(utility.head.bias.grad[-1].item(), 0)

    def test_soft_evaluation_restores_final_then_earlier_stage_without_future_experts(self):
        stream = SimpleNamespace(tasks=('CW', 'TN'), memory_ids={
            t: [f'{t}_{q}' for q in range(62)] for t in ('CW', 'TN')})

        def bank_for(arm, folder):
            model = nn.Module()
            model.trunk = ConsolidatedLoRALinear(nn.Linear(2, 2, bias=False), rank=1)
            model.residual = ResidualLoRALinear(nn.Linear(2, 2, bias=False), rank=1)
            model.visual = nn.ModuleDict({'projection': nn.Linear(2, 2)})
            with torch.no_grad():
                model.trunk.base.weight.zero_()
                model.residual.base.weight.zero_()
            bank = CoMEBank(model, 'S0-3' if arm in adaptive_come.ARMS else arm,
                            {'trunk': model.trunk, 'residual': model.residual}, model.visual)
            return ComeTrainer(arm, model, bank, stream, folder, 'base', 'gate')

        with TemporaryDirectory() as d:
            source = bank_for('S0-3', Path(d))
            files, outputs = [], []
            query = torch.ones(1, 2)
            for i in range(2):
                source.bank.add_expert()
                with torch.no_grad():
                    source.model.residual.A[i].fill_(1)
                    source.model.residual.B[i].fill_(i + 1)
                    source.model.trunk.A[0].fill_(1)
                    source.model.trunk.B[0].fill_(1)
                source.bank.consolidate()
                x = torch.zeros(62, 2816)
                x[:, i] = 1
                source.router.observe(x, i)
                source.router.fit(i+1, 'cpu')
                files.append(source._save(i))
                outputs.append(source.model.residual(source.model.trunk(query)).detach())
            evaluator = bank_for('S0-4', Path(d))
            for i in (1, 0):
                evaluator._load(Path(d), i, files[i])
                self.assertEqual(evaluator.router.num_experts, i+1)
                self.assertEqual(evaluator.bank.num_experts, i+1)
                torch.testing.assert_close(evaluator.model.residual(evaluator.model.trunk(query)), outputs[i])
            evaluator.gate_sha = 'different'
            with self.assertRaisesRegex(ValueError, 'requested S0-3'):
                evaluator._load(Path(d), 1, files[1])

            adaptive = bank_for('S0-7', Path(d))
            adaptive.bank.load_bank_state_dict(source.bank.bank_state_dict())
            adaptive.router = source.router
            with torch.no_grad():
                adaptive.utility.head.bias[1] = 5.
            x = source.router.memory[1][0]
            expected, _ = adaptive.utility(x, source.router)
            folder = Path(d) / 'adaptive'
            folder.mkdir()
            adaptive.output = folder
            checkpoint = adaptive._save(1)
            reloaded = bank_for('S0-7', folder)
            reloaded._load(folder, 1, checkpoint)
            actual, _ = reloaded.utility(x, reloaded.router)
            torch.testing.assert_close(actual, expected)
            with self.assertRaisesRegex(ValueError, 'requested S0-6'):
                bank_for('S0-6', folder)._load(folder, 1, checkpoint)
