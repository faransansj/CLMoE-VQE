"""Answer distillation with real bank projections, token CE, and autograd on CPU."""
import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from ours_core.come_lora import CoMEBank, ResidualLoRALinear
from ours_vlt5.src.answer_distill import _distilled_batch


def _answer_head(tables):
    # Each token's one-hot hidden state selects a column of the expert's real
    # output projection. This gives controlled logits without mocking a model.
    b, length, vocab = tables[0].shape
    features = b * length
    head = ResidualLoRALinear(nn.Linear(features, vocab, bias=False), rank=features, alpha=features)
    bank = CoMEBank(head, 'S0-1', {'lm_head': head}, nn.ModuleDict())
    identity = torch.eye(features)
    with torch.no_grad():
        head.base.weight.zero_()
        for logits in tables:
            expert = bank.add_expert()
            head.A[expert].copy_(identity)
            head.B[expert].copy_(logits.reshape(features, vocab).T)
    return bank, head, identity.view(b, length, features)


def _loss(bank, head, hidden, labels, scores):
    def token_outputs():
        logits = head(hidden)
        return logits, F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction='none')

    return _distilled_batch(bank, token_outputs, labels, scores)


class AnswerDistillationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_per_answer_teacher_gate_scored_loss_and_gradient(self):
        log2 = math.log(2.)
        labels = torch.tensor([[0, -100], [0, 1], [1, -100], [0, -100], [1, -100]])
        scores = torch.tensor([.25, .8, .5, 1., 0.])
        first, second, student = torch.zeros(3, 5, 2, 3).unbind()
        # Equal teacher NLL, different distributions: the lower-index teacher wins.
        first[0, 0, 1] = second[0, 0, 2] = log2
        student[0, 0] = torch.tensor([-2., 1., 0.])
        first[0, 1, 0], student[0, 1, 1] = 30., 30.  # ignored padding
        # The first teacher is better on token 0 but much worse on the EOS token.
        first[1, 0, 0], first[1, 1, 1], second[1, 1, 1] = 5., -9., 5.
        student[2, 0, 1] = 4.  # student beats both teachers
        first[3, 0, 1] = second[3, 0, 1] = student[3, 0, 2] = log2  # student NLL tie
        second[4, 0, 1] = 4.  # counted in gate statistic even with native score zero
        bank, head, hidden = _answer_head((first, second, student))
        loss, stats = _loss(bank, head, hidden, labels, scores)

        # Independent per-token reference: use the known winning expert, compute
        # forward KL from its definition, and use the closed-form logit derivative.
        teacher_ids = [0, 1, None, None, 1]
        ce_sum = kl_sum = 0.
        grad = torch.zeros_like(student)
        for b, teacher in enumerate(teacher_ids):
            weight = scores[b].item() / labels[b].ne(-100).sum().item()
            for t, label in enumerate(labels[b].tolist()):
                if label == -100:
                    continue
                logits = student[b, t].double()
                prob = logits.softmax(-1)
                ce_sum -= weight * prob[label].log().item()
                derivative = prob.clone()
                derivative[label] -= 1
                if teacher is not None:
                    p = ((first, second)[teacher][b, t].double() / 2).softmax(-1)
                    q = (logits / 2).softmax(-1)
                    kl_sum += 4 * weight * (p * (p.log() - q.log())).sum().item()
                    derivative += .25 * 2 * (q - p)
                grad[b, t] = derivative * (weight / len(labels))

        torch.testing.assert_close(stats, scores.new_tensor([3., ce_sum, kl_sum]))
        self.assertFalse(stats.requires_grad)
        torch.testing.assert_close(loss, scores.new_tensor((ce_sum + .25 * kl_sum) / len(labels)))
        loss.backward()
        torch.testing.assert_close(head.B[-1].grad.T.reshape_as(grad), grad)
        self.assertTrue(all(p.grad is None for p in (*head.A[:-1], *head.B[:-1])))
        self.assertEqual((bank.active, head.active), (2, 2))

    def test_no_winning_examples_preserves_native_loss(self):
        labels = torch.tensor([[1, -100]])
        teacher = torch.tensor([[[1., 0., 0.], [0., 0., 0.]]])
        student = torch.tensor([[[0., 3., 0.], [0., 0., 0.]]])
        bank, head, hidden = _answer_head((teacher, student))
        loss, stats = _loss(bank, head, hidden, labels, torch.ones(1))
        ce = F.cross_entropy(student[0, :1], labels[0, :1])
        torch.testing.assert_close(loss, ce)
        torch.testing.assert_close(stats, torch.tensor([0., ce.item(), 0.]))
        loss.backward()
        self.assertLess(head.B[-1].grad[1, 0].item(), 0.)

    def test_native_token_failure_restores_current_expert(self):
        logits = torch.zeros(1, 1, 3)
        bank, head, hidden = _answer_head((logits, logits))
        with self.assertRaises(IndexError):  # real cross entropy: target outside vocab
            _loss(bank, head, hidden, torch.tensor([[3]]), torch.ones(1))
        self.assertEqual((bank.active, head.active), (1, 1))
