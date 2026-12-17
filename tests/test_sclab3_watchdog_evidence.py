"""Local read-only sampler tests; exercise the frozen process-token/optimizer checks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1] / 'scripts/sclab3/xattn_o_comp'
sys.path.insert(0, str(HERE))
import dispatch
import watchdog_evidence as watch


class Observer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for name in ('runs/G0/snap', 'control', 'logs'):
            (self.base/name).mkdir(parents=True)
        self.q = dict(state='WORKERS_ACTIVE', manifest=watch.MANIFEST, supervisor=dispatch.token(os.getpid()),
                      folds={f:dict(state='PENDING') for f in watch.FOLDS})
        self.q['folds']['G0'].update(state='WORKER_SPAWNED', worker=dispatch.token(os.getpid()), uuid='GPU-test', minor=1)
        self.put('control/sealed.json', {'sha256':watch.MANIFEST})
        self.put('runs/G0/population.json', {'fixture':'real file hashed by frozen status'})

    def put(self, name, value):
        (self.base/name).write_text(json.dumps(value))

    def sample(self):
        self.put('control/queue.json', self.q)
        q = dispatch.status(self.base)
        before = copy.deepcopy(q)
        result = watch.observe(self.base, q)
        self.assertEqual(before, q)
        return result

    def test_first_step_scope_and_log_silence(self):
        initial = self.sample()
        row = initial['folds']['G0']
        self.assertEqual(row['worker'], 'ALIVE')
        self.assertFalse(row['optimizer_step_confirmed'])
        self.assertFalse(initial['terminal'])
        step = dict(campaign=watch.SCIENCE, fold='G0', task='CW', stage=0, completed_optimizer_steps=1,
                    device_uuid='GPU-other', population_sha256=dispatch.sha(self.base/'runs/G0/population.json'))
        self.put('runs/G0/first-optimizer-step.json', step)
        self.assertEqual(self.sample(), initial)
        step['device_uuid'] = 'GPU-test'; self.put('runs/G0/first-optimizer-step.json', step)
        self.assertTrue(self.sample()['folds']['G0']['optimizer_step_confirmed'])
        (self.base/'runs/G0/train.log').write_text('training phase opened')
        (self.base/'runs/G0/snap/ours_stage_00_CW.pth').write_bytes(b'partial')
        sample = self.sample(); row = sample['folds']['G0']
        self.assertEqual((row['phase_log_seen'], row['checkpoint_files_seen']), ('train', ['CW']))
        self.assertFalse(sample['aggregate']['gate_confirmed'])
        # Neither a touching queue nor long/quiet phase logs generate duplicate event records.
        (self.base/'runs/G0/train.log').write_text('x'*8192)
        os.utime(self.base/'runs/G0/train.log', (0,0))
        self.assertEqual(sample, self.sample())
        (self.base/'runs/G0/test.log').touch(); (self.base/'runs/G0/decisions-00.jsonl.gz').touch()
        self.assertEqual(self.sample()['folds']['G0']['test_trace_stages_seen'], ['CW'])
        self.assertEqual(self.sample()['folds']['G0']['phase_log_seen'], 'test')

    def test_unreported_exit_then_failed_and_supervisor_loss(self):
        self.q['folds']['G0']['worker'][-1] -= 1  # same PID, wrong process creation tick
        before = self.sample()
        self.assertFalse(before['terminal'])
        self.assertEqual(before['folds']['G0']['worker'], 'NOT_ALIVE_EXIT_UNCONFIRMED')
        self.assertIsNone(before['folds']['G0']['exit_code'])
        self.q['supervisor'][-1] -= 1
        self.q['folds']['G0']['worker'] = dispatch.token(os.getpid())
        stopped = self.sample()
        self.assertTrue(stopped['terminal']); self.assertEqual(stopped['state'], 'INTERRUPTED_INSPECT_ONLY')
        self.assertEqual(stopped['folds']['G0']['worker'], 'ALIVE')  # orphan is not declared failed or killed
        self.q['folds']['G0'].update(state='FAILED', exit=1)
        self.q.update(state='FAILED', detail='fixture: worker failed')
        failed = self.sample()
        self.assertTrue(failed['terminal']); self.assertEqual(failed['folds']['G0']['exit_code'], 1)
        self.assertEqual(failed['folds']['G0']['worker'], 'EXIT_RECORDED')
        self.q.update(state='BLOCKED', detail='fixture: no eligible resource')
        self.assertTrue(self.sample()['terminal'])

    def test_confirm_terminal_aggregate_or_report_discrepancy(self):
        sums = {f:hashlib.sha256(f.encode()).hexdigest() for f in watch.FOLDS}
        for f in watch.FOLDS:
            self.q['folds'][f] = dict(state='PASSED', exit=0, summary_sha256=sums[f])
        self.q['state'] = 'AGGREGATING'
        data = dict(campaign=watch.SCIENCE, gate='passed', folds={f:dict(sha256=h) for f,h in sums.items()})
        self.put('runs/aggregate.json', data)
        self.assertFalse(self.sample()['aggregate']['gate_confirmed'])
        self.q.update(state='PASSED', aggregate_sha256=dispatch.sha(self.base/'runs/aggregate.json'))
        good = self.sample(); self.assertTrue(good['aggregate']['gate_confirmed']); self.assertTrue(good['terminal'])
        self.q['folds']['G1']['exit'] = 1
        self.assertEqual(self.sample()['aggregate']['error'], 'aggregate_fold_receipt_mismatch')
        self.put('runs/aggregate.json', {'gate':'passed'})
        self.assertEqual(self.sample()['aggregate']['error'], 'aggregate_digest_mismatch')
        (self.base/'runs/aggregate.json').unlink()
        self.assertEqual(self.sample()['aggregate']['error'], 'aggregate_missing_or_not_regular')

    def test_private_files_are_never_modified_or_followed(self):
        self.put('control/queue.json', self.q)
        (self.base/'runs/G0/snap/ours_stage_00_CW.pth').symlink_to(self.base/'control/sealed.json')
        (self.base/'runs/G0/test.log').symlink_to(self.base/'control/queue.json')
        q = dispatch.status(self.base)
        def inventory():
            return {p.relative_to(self.base):(p.lstat().st_mtime_ns,p.lstat().st_size)
                    for p in self.base.rglob('*')}
        before = inventory(); receipt = watch.observe(self.base,q)
        self.assertEqual(inventory(), before)
        self.assertEqual(receipt['folds']['G0']['checkpoint_files_seen'], [])
        self.assertIsNone(receipt['folds']['G0']['phase_log_seen'])
        q['manifest'] = 'wrong'
        with self.assertRaisesRegex(ValueError,'sealed'):
            watch.observe(self.base,q)
        self.assertEqual(before, inventory())


if __name__ == '__main__':
    unittest.main()
