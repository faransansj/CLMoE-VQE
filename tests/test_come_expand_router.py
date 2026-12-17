"""Expandable router refits and strict stage restore, without native VL-T5 assets."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from ours_vlt5.src.come_vlt5 import embedding_router_features
from ours_vlt5.src.expand_router import ExpandRouter


class _Bank:
    def __init__(self, count):
        self.num_experts = count
        self.active = count - 1
        self.independent_visual = True

    def set_active(self, expert):
        self.active = expert


class _Teacher(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.bank = bank
        self.config = SimpleNamespace(pad_token_id=0)
        self.shared = nn.Embedding.from_pretrained(torch.eye(3, 768), freeze=True)
        self.scale = nn.Parameter(torch.ones(()))
        self.encodings = []

    def encoder(self, **kwargs):
        self.encodings.append(self.bank.active)
        return self.bank.active

    def forward(self, *, encoder_outputs, **kwargs):
        # One expert wins on each question. The masked position must not affect utility.
        token_losses = ([[.1, .3], [1.2, 90.]], [[.8, 1.], [.4, 100.]])[encoder_outputs]
        return {'loss': self.scale * torch.tensor(token_losses)}


def _batch():
    return dict(input_ids=torch.tensor([[1], [2]]), vis_feats=torch.eye(2, 2048).unsqueeze(1),
                boxes=torch.zeros(2, 1, 4), target_ids=torch.tensor([[2, 1], [1, -100]]))


def _ridge(count, memory=()):
    return SimpleNamespace(num_experts=count, weight=torch.zeros(2816, count), memory=memory)


class ExpandRouterTests(unittest.TestCase):
    def test_first_task_learns_a_local_head_without_advancing_rng_or_using_answers(self):
        bank = _Bank(1)
        model = _Teacher(bank)
        batch = _batch()
        del batch['target_ids']
        x = embedding_router_features(model, batch)
        ridge = _ridge(1)
        for mode in ('task', 'utility', 'both'):
            with self.subTest(mode=mode):
                rng = torch.get_rng_state()
                router = ExpandRouter(mode)
                router.expand(ridge)
                prob, gate = router(x, ridge)
                torch.testing.assert_close(prob, torch.ones(2, 1))
                torch.testing.assert_close(gate, torch.full((2,), {'task': 1., 'utility': 0., 'both': .5}[mode]))
                optimizer = torch.optim.SGD(router.parameters(), lr=.5 if mode != 'both' else 1.)
                router.loss(model, bank, ridge, batch).backward()
                optimizer.step()
                # This update takes a zero-initialized center exactly to the batch centroid.
                for heads in router.heads.values():
                    torch.testing.assert_close(heads[0], x.mean(0))
                torch.testing.assert_close(torch.get_rng_state(), rng)
                self.assertFalse(model.encodings)
                self.assertIsNone(model.scale.grad)

    def test_refit_matches_seen_expert_targets_and_rejects_new_head_on_old_features(self):
        bank = _Bank(2)
        model = _Teacher(bank)
        batch = _batch()
        x = embedding_router_features(model, batch)
        old = -x[:1]
        ridge = _ridge(2, ((old, 0), (x, 1)))
        # Check the real loss against full distributions, including a different probe
        # population for replay and unequal token counts for the current answers.
        q = (-torch.tensor([[.2, .9], [1.2, .4]]) / .5).softmax(-1)
        task_target = torch.tensor([[0., 1.], [0., 1.]])
        for mode in ('task', 'utility', 'both'):
            with self.subTest(mode=mode):
                model.encodings.clear()
                router = ExpandRouter(mode)
                for _ in range(2):
                    router.expand(ridge)
                expected = []
                for name, heads in router.heads.items():
                    with torch.no_grad():
                        heads[0].copy_(x[0] * .1)
                        heads[1].copy_(x[1] * .2)
                    centers = torch.stack(list(heads))
                    distances = (x[:, None] - centers).square().sum(-1)
                    target = task_target if name == 'task' else q
                    logp = (-distances / .2).log_softmax(-1)
                    old_logp = (-(old[:, None] - centers).square().sum(-1) / .2).log_softmax(-1)
                    expected.append((target[:, 1] * distances[:, 1] - (target * logp).sum(1)).mean()
                                    - old_logp[0, 0])
                loss = router.loss(model, bank, ridge, batch)
                torch.testing.assert_close(loss, torch.stack(expected).mean())
                loss.backward()
                for heads in router.heads.values():
                    self.assertIsNone(heads[0].grad)
                    self.assertGreater(heads[1].grad.norm().item(), 0.)
                self.assertIsNone(model.scale.grad)
                self.assertEqual(bank.active, 1)
                self.assertEqual(model.encodings, [] if mode == 'task' else [0, 1])

    def test_expansion_preserves_old_odds_and_restore_ignores_refitted_ridge_weights(self):
        x = torch.eye(2, 2816)
        ridge = _ridge(3)
        router = ExpandRouter('both')
        branches = {name: ExpandRouter(name) for name in ('task', 'utility')}
        for index in range(2):
            router.expand(ridge)
            for name, branch in branches.items():
                branch.expand(ridge)
                center = x[index] * (.5 if name == 'task' else -.2)
                with torch.no_grad():
                    branch.heads[name][-1].copy_(center)
                    router.heads[name][-1].copy_(center)
        old = {name: branch(x, ridge)[0] for name, branch in branches.items()}
        router.expand(ridge)
        for name, branch in branches.items():
            branch.expand(ridge)
            prob, _ = branch(x, ridge)
            torch.testing.assert_close(prob[:, :2] / prob[:, :2].sum(1, keepdim=True), old[name])
        expected = sum(branch(x, ridge)[0] for branch in branches.values()) / 2
        torch.testing.assert_close(router(x, ridge)[0], expected)
        restored = ExpandRouter('both')
        ridge.weight.fill_(float('nan'))
        for _ in range(3):
            restored.expand(ridge)
        restored.load_state_dict(router.state_dict(), strict=True)
        torch.testing.assert_close(restored(x, ridge)[0], expected)
        self.assertEqual(sum(p.numel() for p in restored.parameters() if p.requires_grad), 2 * 2816)
