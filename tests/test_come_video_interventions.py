"""Frozen-video diagnostics on CPU, without pretrained weights or NExT-QA assets."""
import random
import unittest

import torch
from torch import nn

from ours_core.come_lora import CoMEBank, ResidualLoRALinear
from ours_vlt5.src.come_vlt5 import _visual_dispatch
from ours_vlt5.src.video_interventions import ablate, donor_map, perturb
from test_come_temporal import _OrderedVisual


class VideoInputTest(unittest.TestCase):
    def test_donors_are_one_nonself_cycle_independent_of_order_and_duplicates(self):
        ids = ['12', '2', '12', '30', '4', '49', '30']
        state = random.getstate()
        donors = donor_map(ids)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(donors, donor_map(sorted(set(ids), reverse=True)))
        self.assertEqual(set(donors.values()), set(ids))
        reached = set()
        v = ids[0]
        while v not in reached:
            reached.add(v)
            self.assertNotEqual(v, donors[v])
            v = donors[v]
        self.assertEqual(v, ids[0])
        self.assertEqual(reached, set(ids))
        with self.assertRaises(ValueError):
            donor_map(['12', '12'])

    def test_supplied_features_and_ids_without_cross_row_or_dataset_mutation(self):
        ids = ['30', '2', '30']
        x = torch.arange(3 * 16 * 4, dtype=torch.float64).reshape(3, 16, 4)
        original = x.clone()
        donors = {'2': '12', '30': '2', '12': '30'}
        store = {'2': x[1] + 5, '12': x[0] - 17}

        class Videos:
            def get_video_feature(self, video):
                return store[video]

        for kind in ('V1', 'V2', 'V3', 'V4'):
            with self.subTest(kind=kind):
                y, used = perturb(kind, x, ids, donors, Videos() if kind == 'V2' else None)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual((y.device.type, y.dtype), ('cpu', torch.float32))
                self.assertEqual(used, ['2', '12', '2'] if kind == 'V2' else ids)
                if kind == 'V1':
                    self.assertFalse(torch.count_nonzero(y))
                elif kind == 'V2':
                    torch.testing.assert_close(y, torch.stack([store[v] for v in used]).float())
                elif kind == 'V3':
                    orders = ((y[:, :, 0] - x[:, :1, 0]) / 4).long()
                    self.assertEqual(orders[0].tolist(), orders[2].tolist())
                    self.assertFalse(torch.equal(orders[0], orders[1]))
                    for i, order in enumerate(orders):
                        self.assertEqual(sorted(order.tolist()), list(range(16)))
                        self.assertNotEqual(order.tolist(), list(range(16)))
                        torch.testing.assert_close(y[i], x[i, order].float())
                    again, _ = perturb(kind, x[[1, 2]], ['2', '30'], None, None)
                    torch.testing.assert_close(y[[1, 2]], again)
                else:
                    torch.testing.assert_close(y, x.float().mean(1, keepdim=True).expand_as(y))
                # Even a downstream write must not poison a later condition.
                y[0, 0, 0] = -1000.
                torch.testing.assert_close(x, original)
                torch.testing.assert_close(store['2'], original[1] + 5)
                self.assertEqual(ids, ['30', '2', '30'])


class VideoAblationTest(unittest.TestCase):
    @torch.no_grad()
    def test_each_path_uses_native_or_mixed_outputs_and_restores_on_error(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(10)
        shared = nn.Embedding(16, 4)
        native = _OrderedVisual(shared)
        components = nn.ModuleDict({name: m for name, m in native.named_children() if m is not shared})
        groups = {
            'encoder': ['encoder.block.0.layer.0.SelfAttention.' + k for k in ('q', 'v')],
            'decoder': ['decoder.block.0.layer.0.SelfAttention.' + k for k in ('q', 'v')],
            'cross': ['decoder.block.0.layer.1.EncDecAttention.' + k for k in ('q', 'v', 'o')],
            'ffn': [f'{side}.block.0.layer.{i}.DenseReluDense.{k}'
                    for side, i in [('encoder', 1), ('decoder', 2)] for k in ('wi', 'wo')],
            'head': ['lm_head'],
        }
        layers = {name: ResidualLoRALinear(nn.Linear(4, 4), rank=2, alpha=4)
                  for names in groups.values() for name in names}
        bank = CoMEBank(nn.Module(), 'S0-1', layers, components)
        visual = _visual_dispatch(native, bank, tuple(components))
        for i in range(2):
            bank.add_expert()
            bank.modules['feat_embedding'][i].weight[0].add_(i + 1)
            for p in layers.values():
                p.B[i].normal_()
        bank.set_mixture(torch.tensor([[1, 0], [0, 1]]), torch.tensor([[.7, .3], [.6, .4]]))
        feats, boxes, order = torch.randn(2, 16, 5), torch.randn(2, 16, 4), torch.arange(16)[None]
        x = torch.randn(2, 3, 4)
        base = {name: p.base(x) for name, p in layers.items()}
        base['visual'] = native(feats, boxes, order)

        def outputs():
            return {**{name: p(x) for name, p in layers.items()}, 'visual': visual(feats, boxes, order)}

        mixed = outputs()
        for name in base:
            self.assertFalse(torch.allclose(base[name], mixed[name]), name)
        groups.update(visual=['visual'], lora=list(layers), backbone=[*layers, 'visual'])
        for suffix, disabled in groups.items():
            with self.subTest(condition=suffix):
                with self.assertRaisesRegex(RuntimeError, 'interrupt inference'):
                    with ablate(bank, 'V5-' + suffix):
                        for name, y in outputs().items():
                            torch.testing.assert_close(y, (base if name in disabled else mixed)[name])
                        raise RuntimeError('interrupt inference')
                for name, y in outputs().items():
                    torch.testing.assert_close(y, mixed[name])


if __name__ == '__main__':
    unittest.main()
