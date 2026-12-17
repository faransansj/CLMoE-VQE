"""Strict ordering and parity gates for the final-CH worker (no GPU or model import)."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.rebuttal.zero_expert.worker import native_parity, panel_parts
from scripts.yonsei_dc1.ours.topk_calib.calibrate import DecisionEngine
from scripts.yonsei_dc1.ours.factorial_a.replay_trace import digest


class WorkerGates(unittest.TestCase):
    def test_calibrated_route_must_match_even_when_both_experts_answer_identically(self):
        engine = DecisionEngine(dict(eos_token_id=1, max_length=20))
        # Top-1 and runner both emit 'yes', but the historical sum rule chooses expert 3.
        rec = ['video_1', 0, 'yes', 0., -1., 3, -.25, -.25, 'yes', 3,
               [1], [-1.], [1], [-.25], 3, True]
        row = dict(question_id='video_1', top1_expert=0, top1='yes', calibrated_expert=0, calibrated='yes')
        with self.assertRaisesRegex(ValueError, 'parity'):
            native_parity(row, rec, engine, ('sum', 1., None))
        row.update(calibrated_expert=3, calibrated='no')
        with self.assertRaisesRegex(ValueError, 'parity'):
            native_parity(row, rec, engine, ('sum', 1., None))

    def test_off_panel_anchors_are_consumed_and_not_scored_twice(self):
        parts = [('CW', None), ('DB', None), ('DB', 'G0'), ('DB', 'G1')]
        records = [[t, g, rows] for (t, g), rows in zip(parts, [
            [['cw']], [['novel'], ['seen']], [['novel']], [['seen']]])]
        self.assertEqual(self.replay(parts, records, 'test'), [('DB', 'G0', [['novel']]), ('DB', 'G1', [['seen']])])

    def test_missing_extra_or_reordered_questions_fail_closed(self):
        parts = [('DB', 'G1')]
        correct = [['DB', 'G1', [['a'], ['b']]]]
        for bad, error in (([], 'Missing'), (correct * 2, 'Extra'),
                           ([['DB', 'G1', [['b'], ['a']]]], 'population'),
                           ([['DB', 'G1', [['a'], ['a']]]], 'population')):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.replay(parts, bad, 'val', official=correct)

    def test_held_out_validation_group_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Held-out'):
            self.replay([('DB', 'G0')], [['DB', 'G0', [['q']]]], 'val')

    @staticmethod
    def replay(parts, records, split, official=None):
        pop = {(t, g): dict(count=len(rows), ids_sha256=digest([r[0] for r in rows]))
               for t, g, rows in (records if official is None else official)}
        protocol = SimpleNamespace(parts=lambda fold, split: parts, digest=digest,
                                   population=lambda ready, split, t, g: pop[t, g])
        with TemporaryDirectory() as d:
            path = Path(d) / 'trace.jsonl.gz'
            with gzip.open(path, 'wt') as f:
                for rec in records:
                    f.write(json.dumps(rec) + '\n')
            return list(panel_parts(protocol, {}, 'G0', split, path))


if __name__ == '__main__':
    unittest.main()
