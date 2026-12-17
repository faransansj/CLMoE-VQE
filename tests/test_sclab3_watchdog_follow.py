"""Real CLI and read-only follow loop, transported only through a local Python subprocess."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parents[1] / 'scripts/sclab3/xattn_o_comp'
sys.path.insert(0, str(HERE))
import dispatch
import watchdog
from watchdog_evidence import SCIENCE

# Echo one genuine frame, then emulate damage at the transport boundary on request.
LOOPBACK = '''
import builtins,json,os,shlex,sys,time
from pathlib import Path
root,mode=Path(sys.argv[1]),sys.argv[2]
opts=json.loads((root/'expected-options.json').read_text())
assert sys.argv[3:-1] == opts, sys.argv[3:-1]
argv=shlex.split(sys.argv[-1]); assert argv[:3] == ['/usr/bin/python3','-ISB','-c'] and len(argv)==4
with (root/'connections').open('a') as f:f.write('loopback\\n')
if mode!='normal':
    original=builtins.print
    def cut(frame, **kwargs):
        original(frame, **kwargs)
        while not (root/'cut').exists():time.sleep(.01)
        if mode=='disconnect':os._exit(255)
        if mode=='truncated':sys.stdout.write(frame[:-1])
        elif mode=='wrong-campaign':
            bad=json.loads(frame);bad['evidence']['campaign']='unrelated';sys.stdout.write(json.dumps(bad)+'\\n')
        elif mode=='oversized':sys.stdout.write('x'*(2<<20)+'\\n')
        else:raise AssertionError(mode)
        sys.stdout.flush();os._exit(0)
    builtins.print=cut
exec(argv[-1])
'''


class Follow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.base = self.tmp/'server'; self.base.mkdir(mode=0o700)
        for name in ('logs','control','runs'):
            (self.base/name).mkdir(mode=0o700)
        self.art = self.tmp/'workstation'; self.art.mkdir(mode=0o700)
        self.last = self.art/'latest-status.json'
        control = self.base/'control'
        shutil.copyfile(watchdog.ART/'manifest.json', control/'manifest.json')
        dispatch.dump(control/'sealed.json', {'sha256': watchdog.PIN})
        token = dispatch.token(os.getpid())
        self.q = {'state':'WORKERS_ACTIVE', 'manifest':watchdog.PIN, 'supervisor':token, 'folds':{}}
        for i,fold in enumerate(dispatch.FOLDS,1):
            self.q['folds'][fold] = {'state':'WORKER_SPAWNED','minor':i,'uuid':f'GPU-00000000-0000-0000-0000-{i:012d}','worker':token}
        self.queue = control/'queue.json'; dispatch.dump(self.queue, self.q)
        self.shim = self.tmp/'loopback.py'; self.shim.write_text(LOOPBACK)
        (self.tmp/'expected-options.json').write_text(json.dumps(watchdog.SSH[1:]))

    def start(self, mode='normal'):
        # Only redirect physical host, cadence, local output and SSH executable;
        # no production target is contacted, and no fixture hook enters release code.
        setup = (f"d=sys.modules['dispatch'];w=sys.modules['watchdog_control'];from pathlib import Path;"
                 f"d.BASE=Path({str(self.base)!r});d.owner_host=lambda:None;w.INTERVAL=.03\n")
        runner = (f"import sys;from pathlib import Path;sys.path.insert(0,{str(HERE)!r});import watchdog as w;"
                  f"orig=w.bootstrap;w.bootstrap=lambda:orig()+{setup!r};w.ART=Path({str(self.art)!r});"
                  f"w.SSH=[sys.executable,{str(self.shim)!r},{str(self.tmp)!r},{mode!r},*w.SSH[1:]];"
                  "sys.argv=['watchdog.py','follow'];sys.exit(w.main())")
        self.p = subprocess.Popen([sys.executable,'-IB','-c',runner],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.addCleanup(self.cleanup_process,self.p)

    def cleanup_process(self,p):
        (self.tmp/'cut').touch()
        if p.poll() is None:p.terminate()
        p.communicate(timeout=5)

    def first(self):
        end = time.monotonic()+10
        while not self.last.exists():
            if self.p.poll() is not None:self.fail(self.p.communicate()[1].decode())
            self.assertLess(time.monotonic(),end,'first real frame not published');time.sleep(.01)
        raw = self.last.read_bytes(); snap = json.loads(raw)
        self.assertEqual(snap['observer_state'],'NOT_ATTACHED');self.assertEqual(snap['evidence']['state'],'WORKERS_ACTIVE')
        self.assertGreater(snap['received_ns'],0);self.assertGreater(snap['observed_ns'],0)
        self.assertEqual(snap['evidence']['manifest'],watchdog.PIN);self.assertFalse(snap['evidence']['terminal'])
        self.assertFalse((self.base/'logs/watchdog').exists())
        return raw

    def finish(self, success):
        _,err = self.p.communicate(timeout=10)
        self.assertEqual(self.p.returncode==0,success,err.decode());self.assertEqual((self.tmp/'connections').read_text(),'loopback\n')
        self.assertFalse((self.base/'logs/watchdog').exists());self.assertEqual(set(self.art.iterdir()),{self.last})

    def mark_passed(self):
        results = {}
        for fold,row in self.q['folds'].items():
            digest = hashlib.sha256(fold.encode()).hexdigest();row.update(state='PASSED',exit=0,summary_sha256=digest);results[fold]={'sha256':digest}
        raw = json.dumps({'campaign':SCIENCE,'gate':'passed','folds':results}).encode();(self.base/'runs/aggregate.json').write_bytes(raw)
        self.q.update(state='PASSED',aggregate_sha256=hashlib.sha256(raw).hexdigest());dispatch.dump(self.queue,self.q)

    def test_running_then_verified_terminal_one_connection(self):
        self.start();self.first()
        with self.last.open('rb') as previous:
            old_inode=os.fstat(previous.fileno()).st_ino;self.mark_passed();self.finish(True)
            self.assertTrue(json.load(previous)['evidence']['state']=='WORKERS_ACTIVE')
            self.assertNotEqual(self.last.stat().st_ino,old_inode)
        ev=json.loads(self.last.read_bytes())['evidence'];self.assertTrue(ev['terminal']);self.assertTrue(ev['aggregate']['gate_confirmed']);self.assertEqual(ev['state'],'PASSED')

    def test_failed_first_sample_no_observer_or_success(self):
        self.q.update(state='FAILED',detail='synthetic fixture exit');dispatch.dump(self.queue,self.q);self.start();self.finish(False)
        snap=json.loads(self.last.read_bytes());self.assertEqual(snap['observer_state'],'NOT_ATTACHED');self.assertEqual(snap['evidence']['state'],'FAILED');self.assertFalse(snap['evidence']['aggregate']['gate_confirmed'])

    def test_unverified_pass_is_not_success(self):
        self.mark_passed();(self.base/'runs/aggregate.json').write_bytes(b'{}');self.start();self.finish(False)
        ev=json.loads(self.last.read_bytes())['evidence'];self.assertTrue(ev['terminal']);self.assertFalse(ev['aggregate']['gate_confirmed'])

    def check_cut(self,mode):
        original_queue=self.queue.read_bytes();self.start(mode);good=self.first();(self.tmp/'cut').touch();self.finish(False)
        self.assertEqual(self.last.read_bytes(),good);self.assertEqual(self.queue.read_bytes(),original_queue)

    def test_disconnect_preserves_last_frame(self):self.check_cut('disconnect')
    def test_partial_frame_preserves_last_frame(self):self.check_cut('truncated')
    def test_other_campaign_preserves_last_frame(self):self.check_cut('wrong-campaign')
    def test_oversized_frame_preserves_last_frame(self):self.check_cut('oversized')


if __name__=='__main__':unittest.main()
