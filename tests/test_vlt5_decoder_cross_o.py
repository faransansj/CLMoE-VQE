"""CPU contract: real T5 attention, tiny width, all 12 encoder/decoder blocks."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration
from ours_vlt5.src.ours_vlt5 import attach_ours, parse_ours_args
from ours_vlt5.src.warm_decoder_cross_o import initialize_warm


class DecoderCrossOutputTest(unittest.TestCase):
    def test_expansion_rng_gradients_freezing_and_strict_reload(self):
        self.assertFalse(parse_ours_args(['--ours_router_memory', '62'])[0].ours_decoder_cross_o)
        config = T5Config(vocab_size=32, d_model=8, d_kv=4, d_ff=16, num_heads=2,
                          num_layers=12, num_decoder_layers=12, dropout_rate=0, decoder_start_token_id=0)
        base = T5ForConditionalGeneration(config)
        visual = base.encoder.visual_embedding = nn.Module()
        visual.feat_embedding, visual.absolute_vis_pos_embedding = nn.Linear(6, 8), nn.Linear(5, 8)
        control, model, reloaded = [copy.deepcopy(base) for _ in range(3)]
        old = attach_ours(control, allow_tiny=True)
        bank = attach_ours(model, allow_tiny=True, decoder_cross_o=True)
        out = {f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)}
        self.assertEqual(set(bank.projections) - old.projections.keys(), out)
        self.assertEqual((len(old.projections), len(bank.projections)), (72, 84))
        torch.manual_seed(10)
        old.add_expert()
        rng = torch.get_rng_state()
        torch.manual_seed(10)
        bank.add_expert()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for n, p in old.projections.items():
            self.assertTrue(torch.equal(p.A[0], bank.projections[n].A[0]))
            self.assertTrue(torch.equal(p.B[0], bank.projections[n].B[0]))
        self.assertEqual(len({bank.projections[n].A[0].detach().numpy().tobytes() for n in out}), 12)
        with tempfile.TemporaryDirectory() as temp:
            initialize_warm(bank, 0, Path(temp))
            opt = torch.optim.SGD(bank.trainable_parameters(), lr=.01)
            x = torch.tensor([[2, 7, 5]])
            model(input_ids=x, labels=x).loss.backward()
            for n in out:
                self.assertGreater(bank.projections[n].B[0].grad.norm().item(), 0.)
            opt.step()
            bank.add_expert()
            initialize_warm(bank, 1, Path(temp))
        trained = bank.bank_state_dict()
        for mod in bank.projections.values():
            for factors in (mod.A, mod.B):
                self.assertTrue(torch.equal(factors[0], factors[1]))
                self.assertNotEqual(factors[0].data_ptr(), factors[1].data_ptr())
                self.assertFalse(factors[0].requires_grad)
                self.assertTrue(factors[1].requires_grad)
        strict = attach_ours(reloaded, allow_tiny=True, decoder_cross_o=True)
        strict.load_bank_state_dict(trained, strict=True)
        self.assertTrue(torch.equal(model(input_ids=x, labels=x).logits, reloaded(input_ids=x, labels=x).logits))
        with self.assertRaisesRegex(RuntimeError, 'projection keys differ'):
            old.load_bank_state_dict(trained, strict=True)
        with self.assertRaisesRegex(RuntimeError, 'projection keys differ'):
            strict.load_bank_state_dict({**trained, 'projections': old.bank_state_dict()['projections']}, strict=True)


if __name__ == '__main__':
    unittest.main()
