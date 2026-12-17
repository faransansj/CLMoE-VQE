"""CPU-only Stage 0-0 contracts; no native assets, downloads or model training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from ours_vlt5.src.come_vlt5 import embedding_router_features
from scripts.stage0_come import router_gate as gate
from scripts.stage0_come.native_gate_inputs import READINESS_SHA256


class EncoderFreeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(pad_token_id=0)
        self.shared = nn.Embedding(5, 768)
        with torch.no_grad():
            self.shared.weight.zero_()
            self.shared.weight[0, 7] = 90  # padding cannot contribute to a question
            self.shared.weight[1, 0] = self.shared.weight[2, 1] = 1
            self.shared.weight[3, 0] = self.shared.weight[4, 0] = 1


class Records:
    def __init__(self, video, tokens):
        self.data = [dict(video=video, qid=i, token=t) for i, t in enumerate(tokens)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

    def collate_fn(self, rows):
        return dict(input_ids=torch.tensor([[r['token'], 0] for r in rows]),
                    vis_feats=torch.zeros(len(rows), 1, 2048),
                    question_ids=[gate.record_id('nextqa', r) for r in rows])


def encoder_features(model, bank, batch):
    x = torch.zeros(len(batch['input_ids']), 2816)
    return x.scatter_(1, batch['input_ids'][:, :1] % 2, 1.)


class FeatureTest(unittest.TestCase):
    def test_normalizes_each_mean_separately_without_encoder_or_padding(self):
        model = EncoderFreeModel()
        visual = torch.zeros(1, 2, 2048)
        visual[0, 0, 0], visual[0, 1, 1] = 3., 4.
        result = embedding_router_features(model, dict(vis_feats=visual, input_ids=torch.tensor([[1, 0, 2]])))
        expected = torch.zeros(1, 2816)
        expected[0, :2] = torch.tensor([.6, .8])
        expected[0, 2048:2050] = 2**-.5
        torch.testing.assert_close(result, expected)
        with self.assertRaisesRegex(ValueError, 'entirely of padding'):
            embedding_router_features(model, dict(vis_feats=visual, input_ids=torch.zeros(1, 3, dtype=torch.long)))

    def test_sampling_is_over_ids_not_duplicate_annotation_rows(self):
        rows = [{'question_id': i} for i in range(50)]
        doubled = rows[:3] * 10 + rows
        pick = lambda records: [records[i]['question_id'] for i in gate.sample_ids('vqav2', records, 10, 14, {3})]
        self.assertEqual(pick(rows), pick(doubled))
        self.assertNotIn(3, pick(rows))
        with self.assertRaisesRegex(ValueError, 'distinct train IDs'):
            gate.sample_ids('vqav2', doubled, 51, 14, set())

    def test_native_collator_cannot_relabel_selected_rows(self):
        ds = Records(1, [1, 2, 3])
        native_collate = ds.collate_fn
        ds.collate_fn = lambda rows: native_collate(rows[::-1])
        with self.assertRaisesRegex(ValueError, 'Collated question IDs'):
            list(gate.paired_batches(ds, [2, 0], 'nextqa', SimpleNamespace(batch_size=2, num_workers=0)))


class GateTest(unittest.TestCase):
    def test_fit_on_train_and_score_paired_full_validation(self):
        datasets = {'a': (Records(10, [1, 1, 1]), Records(20, [3, 3])),
                    'b': (Records(30, [2, 2, 2]), Records(40, [4]))}
        selection = {split: {} for split in ('train', 'val')}
        for task, pair in datasets.items():
            for split, ds in zip(selection, pair):
                ids = [gate.record_id('nextqa', r) for r in ds.data]
                selection[split][task] = dict(count=len(ids), ids_sha256=gate.id_digest(ids))
        args = SimpleNamespace(dataset='nextqa', batch_size=2, num_workers=0,
                               gate_provenance=dict(readiness_sha256=READINESS_SHA256['nextqa'],
                                                    selection=selection, model_files_sha256={}))
        with patch.dict(gate.STANDARDS, nextqa=(10, 2, 6, 3, tuple(datasets))), \
                patch.dict(gate.INPUT_PINS, nextqa=gate.input_digest(args.gate_provenance)):
            report = gate.evaluate(args, EncoderFreeModel(), None, encoder_features, datasets)
            self.assertEqual((report['summary']['encoder_correct'], report['summary']['embedding_correct']), (3, 2))
            self.assertFalse(report['summary']['passed'])
            self.assertEqual(report['parts']['b']['validation'], [['40_0', 1, 0]])
            # A substituted ID must fail even though all task totals and predictions still match.
            report['parts']['a']['validation'][0][0] = '99_0'
            with self.assertRaisesRegex(ValueError, 'validation ID coverage'):
                gate.summarize(report)
            selection['val']['a']['ids_sha256'] = gate.id_digest(['99_0', '20_1'])
            with self.assertRaisesRegex(ValueError, 'Unrecognized native population'):
                gate.summarize(report)

    def test_combine_replays_evidence_and_uses_both_inclusive_percentage_point_gates(self):
        standards = {name: (seed, 1, 2, 100, ('a', 'b')) for name, seed in [('nextqa', 10), ('vqav2', 66666)]}
        def receipt(dataset, extra_error=False):
            seed, budget, _, _, tasks = standards[dataset]
            parts, train, val = {}, {}, {}
            for label, (task, count) in enumerate(zip(tasks, (99, 1))):
                ids = list(range(label * 99, label * 99 + count))
                memory = [label + 100]
                parts[task] = dict(memory_ids=memory, sampling_seed=seed + label,
                                   validation=[[q, label, 0 if label else int(extra_error and q == 0)] for q in ids])
                val[task] = dict(count=count, ids_sha256=gate.id_digest(ids))
                train[task] = dict(count=1, ids_sha256=gate.id_digest(memory))
            report = dict(schema=gate.SCHEMA, device='cpu', protocol='standard', dataset=dataset,
                          tasks=list(tasks), seed=seed, memory_per_task=budget, router=gate.ROUTER, parts=parts,
                          provenance=dict(readiness_sha256=READINESS_SHA256[dataset], model_files_sha256={},
                                          selection=dict(train=train, val=val)))
            gate.INPUT_PINS[dataset] = gate.input_digest(report['provenance'])
            report['summary'] = gate.summarize(report)
            return report
        with patch.dict(gate.STANDARDS, standards), patch.dict(gate.INPUT_PINS), TemporaryDirectory() as d:
            a, b = (Path(d) / name for name in standards)
            a.write_text(json.dumps(receipt('nextqa')))
            b.write_text(json.dumps(receipt('vqav2')))
            self.assertEqual(gate.combine([a, b])['router_for_all_s0_arms'], 'embedding')
            with self.assertRaisesRegex(ValueError, 'one receipt for each dataset'):
                gate.combine([a, a])
            fail = receipt('vqav2', extra_error=True)
            b.write_text(json.dumps(fail))
            verdict = gate.combine([b, a])
            self.assertFalse(verdict['passed'])
            self.assertEqual(verdict['router_for_all_s0_arms'], 'w0_encoder')
            self.assertEqual(verdict['efficiency_gate'], 'deployment storage <= S0-0')
            fail['summary']['passed'] = True
            b.write_text(json.dumps(fail))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                gate.combine([a, b])


if __name__ == '__main__':
    unittest.main()
