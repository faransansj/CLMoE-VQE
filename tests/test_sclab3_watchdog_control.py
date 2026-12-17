"""One real detached observer on a tiny local queue, over a throwaway non-network transport."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE=Path(__file__).resolve().parents[1]/'scripts/sclab3/xattn_o_comp';sys.path.insert(0,str(HERE))
import dispatch, watchdog


class WatchdogControl(unittest.TestCase):
    def test_detach_singleton_and_terminal_without_spawn(self):
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);base=tmp/'private';base.mkdir(mode=0o700)
            for n in ('control','logs','runs'):(base/n).mkdir(mode=0o700)
            ctl=base/'control';shutil.copyfile(watchdog.ART/'manifest.json',ctl/'manifest.json');(ctl/'sealed.json').write_text(json.dumps({'sha256':watchdog.PIN}))
            # Use our real kernel identity solely as a synthetic liveness token. No training program exists here.
            q=dict(state='WORKERS_ACTIVE',manifest=watchdog.PIN,supervisor=dispatch.token(os.getpid()),folds={n:dict(state='WORKER_SPAWNED',worker=dispatch.token(os.getpid()),minor=i,uuid='fixture-'+n) for i,n in enumerate(dispatch.FOLDS,1)})
            queue=ctl/'queue.json';dispatch.dump(queue,q);original=queue.read_bytes();shim=tmp/'loopback.py';shim.write_text('import shlex,sys\nassert sys.argv[1]=="-T"\nexec(shlex.split(sys.argv[-1])[-1])\n')
            # Only replace physical host/mount and cadence. Current UID, queue, frozen status,
            # output paths, flock, inherited FD, readiness pipe, session and actual process are real.
            bootshim=f"d=sys.modules['dispatch'];w=sys.modules['watchdog_control'];from pathlib import Path;d.BASE=Path({str(base)!r});d.owner_host=lambda:None;w.INTERVAL=.05\n"
            def invoke(action):
                runner=f"import sys;sys.path.insert(0,{str(HERE)!r});import watchdog as w;original=w.bootstrap;w.bootstrap=lambda:original()+{bootshim!r};w.SSH=[sys.executable,{str(shim)!r},'-T'];sys.argv=['watchdog.py',{action!r}];sys.exit(w.main())"
                proc=subprocess.run([sys.executable,'-IB','-c',runner],capture_output=True,timeout=30);self.assertEqual(proc.returncode,0,proc.stderr.decode());return json.loads(proc.stdout)
            d=base/'logs/watchdog';self.assertEqual(invoke('status')['observer_state'],'NOT_ATTACHED');self.assertFalse(d.exists())
            first=invoke('start');self.assertEqual(first['action'],'ATTACHED');pid=first['observer_pid'];self.assertTrue(first['observer_alive']);self.assertEqual(os.getsid(pid),pid);self.assertTrue(all(not r['optimizer_step_confirmed'] for r in first['evidence']['folds'].values()))
            again=invoke('start');self.assertEqual((again['action'],again['observer_pid']),('EXISTING_OBSERVER',pid));self.assertEqual(invoke('status')['observer_pid'],pid);self.assertEqual(queue.read_bytes(),original);self.assertEqual(len((d/'events.jsonl').read_text().splitlines()),1)
            q['state']='FAILED';q['detail']='fixture ended';dispatch.dump(queue,q);end=time.monotonic()+5;last={}
            while time.monotonic()<end:
                last=json.loads((d/'latest.json').read_text())
                if last['observer_state']=='STOPPED_TERMINAL' and not dispatch.alive(last['observer_process']):break
                time.sleep(.05)
            self.assertEqual(last['evidence']['state'],'FAILED');self.assertFalse(dispatch.alive(last['observer_process']));self.assertEqual(len((d/'events.jsonl').read_text().splitlines()),2)
            # An already-finished queue before its first attach has no daemon or PID, including on status.
            d.rename(base/'logs/prior-observer');done=invoke('start');self.assertEqual(done['action'],'TERMINAL_NO_DAEMON');self.assertFalse(done['observer_alive']);terminal=invoke('status');self.assertIsNone(terminal['observer_pid']);self.assertFalse(terminal['evidence']['aggregate']['gate_confirmed']);self.assertFalse(any((base/'runs').iterdir()));self.assertEqual(set(x.name for x in ctl.iterdir()),{'sealed.json','manifest.json','queue.json'})


if __name__=='__main__':unittest.main()
