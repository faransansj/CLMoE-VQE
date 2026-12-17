"""Local control-plane unit checks only: no login, hardware access, trainer, or scores."""
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SRC = Path(__file__).resolve().parents[1] / 'scripts/sclab3/vqa_rank16/remote.py'
spec = importlib.util.spec_from_file_location('vqa_rank16_guard', SRC)
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


class RankAdmission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.previous = os.open('.', os.O_DIRECTORY)
        os.chdir(self.temp.name)
        self.addCleanup(self.leave)

    def leave(self):
        os.fchdir(self.previous); os.close(self.previous)

    def test_blocked_gpu_does_not_claim_or_create_outputs(self):
        candidate = {'minor': 2, 'uuid': 'unit-test-only', 'graphics_pids': [99]}
        class Guard:
            @staticmethod
            def inspect():
                return dict(idle=[],allocation_needed_for=[candidate],rejected=[])
        fd = os.open('.', os.O_DIRECTORY)
        try:
            with patch.object(remote, 'room', return_value={}):
                row, code = remote.start(fd,Guard,'not-a-seal')
            self.assertNotEqual(code, 0)
            self.assertEqual(row['state'], 'BLOCKED')
            self.assertEqual(row['allocation_needed_for'], [candidate])
            self.assertFalse(row['optimizer_step_confirmed'])
            self.assertEqual(list(Path('.').iterdir()), [])
        finally:
            os.close(fd)

    def test_existing_empty_claim_cannot_restart(self):
        remote.RUN.mkdir(mode=0o700)
        row, code = remote.start(-1, None, 'not-a-seal')
        self.assertNotEqual(code, 0)
        self.assertEqual(row['state'], 'INTERRUPTED')
        self.assertIn('start_refused', row)
        self.assertFalse(row['session_alive'])
        self.assertEqual(list(remote.RUN.iterdir()), [])

    def test_spawned_is_not_step_and_failure_is_terminal(self):
        remote.RUN.mkdir(mode=0o700)
        row = dict(state='WORKER_SPAWNED',supervisor={'pid':1},worker={'pid':2})
        remote.publish(row)
        with patch.object(remote,'alive',return_value=True):
            self.assertEqual(remote.status(None)['state'], 'WORKER_SPAWNED')
            step = remote.RUN / 'first-optimizer-step.json'
            step.write_text('{')
            self.assertFalse(remote.status(None)['optimizer_step_confirmed'])
            step.write_text(json.dumps({'optimizer_step_confirmed':True}))
            self.assertEqual(remote.status(None)['state'], 'TRAINING_CONFIRMED')
            remote.publish(dict(row,state='FAILED',exit_code=1))
            self.assertEqual(remote.status(None)['state'], 'FAILED')
        with self.assertRaises(FileNotFoundError):
            remote.validate()

    def test_duplicate_start_while_admission_is_locked(self):
        first = os.open('.', os.O_DIRECTORY); second = os.open('.', os.O_DIRECTORY)
        try:
            remote.fcntl.flock(first, remote.fcntl.LOCK_EX)
            row, code = remote.start(second,None,'not-a-seal')
            self.assertNotEqual(code,0)
            self.assertEqual(row['state'],'BLOCKED')
            self.assertFalse(remote.RUN.exists())
        finally:
            os.close(first); os.close(second)


class AllocationPolicy(unittest.TestCase):
    def test_receipt_cannot_override_busy_process_or_minor_six(self):
        def module(name, path):
            s = importlib.util.spec_from_file_location(name,path)
            m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
            return m
        preflight = module('rank16_test_preflight', SRC.parents[1]/'xattn_o_v1/preflight.py')
        with patch.dict(sys.modules, {'preflight':preflight}):
            alloc = module('rank16_test_allocation', SRC.with_name('allocation.py'))
        uuid = 'GPU-aabbccdd-0011-2233-4455-66778899aabb'
        receipt = dict(uuid=uuid,minor=3,pid=401,uid=117,ticks=765)
        def inspect(minor,kind,memory,proc_ticks=765):
            xml = f'''<inventory><gpu><product_name>NVIDIA L40S</product_name><minor_number>{minor}</minor_number>
            <uuid>{uuid}</uuid><fb_memory_usage><used>{memory} MiB</used></fb_memory_usage>
            <utilization><gpu_util>0 %</gpu_util></utilization><processes><process_info><type>{kind}</type>
            <process_name>/usr/bin/gnome-shell</process_name><pid>401</pid><used_memory>6 MiB</used_memory>
            </process_info></processes></gpu></inventory>'''
            node = SimpleNamespace(st_mode=stat.S_IFCHR,st_rdev=os.makedev(195,minor))
            with (patch.object(alloc,'allocation',return_value=receipt),
                  patch.object(alloc.subprocess,'check_output',return_value=xml),
                  patch.object(Path,'lstat',return_value=node), patch.object(os,'access',return_value=True),
                  patch.object(preflight,'_shell_error',return_value='proc_exe_permission_denied'),
                  patch.object(preflight,'_observed_owner',return_value='gdm'),
                  patch.object(alloc,'proc_identity',return_value=(117,proc_ticks,'S')),
                  patch.object(alloc.pwd,'getpwnam',return_value=SimpleNamespace(pw_uid=117))):
                return alloc.inspect()
        self.assertEqual(inspect(3,'G',17)['idle'][0]['uuid'],uuid)
        for minor,kind,used in ((6,'G',17),(3,'C',17),(3,'G',65)):
            report = inspect(minor,kind,used)
            self.assertFalse(report['idle']); self.assertFalse(report['allocation_needed_for'])
        stale = inspect(3,'G',17,proc_ticks=766)
        self.assertFalse(stale['idle'])
        self.assertEqual(stale['allocation_needed_for'][0]['graphics_pids'],[401])


if __name__ == '__main__':
    unittest.main()
