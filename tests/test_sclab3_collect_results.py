"""One real frozen fetch over a non-network subprocess; never launch science or contact a server."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parents[1] / 'scripts/sclab3/xattn_o_comp'
sys.path.insert(0, str(HERE))
import collect_results as collect
import dispatch


LOOPBACK = '''
import io,json,os,shlex,sys,time,types
from pathlib import Path
root,mode=Path(sys.argv[1]),sys.argv[2]
assert sys.argv[3:-1]==json.loads((root/'ssh-options').read_text())
argv=shlex.split(sys.argv[-1]);assert argv[:3]==['/usr/bin/python3','-ISB','-c'] and len(argv)==4
with (root/'contacts').open('a') as f:f.write('one\\n')
real_sleep=time.sleep;time.sleep=lambda secs:real_sleep(.03)
if mode=='normal':exec(argv[3]);sys.exit(0)
# Frozen receiver still runs and produces the bytes. Cut only the tiny fixture stream.
out=sys.stdout;buf=io.BytesIO();sys.stdout=types.SimpleNamespace(buffer=buf)
try:exec(argv[3])
finally:sys.stdout=out
raw=buf.getvalue();assert 0<len(raw)<32768
if mode in ('unsafe-member','wrong-manifest'):
    import tarfile
    revised=io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as old, tarfile.open(fileobj=revised,mode='w:gz') as new:
        for info in old:
            data=old.extractfile(info).read()
            if mode=='wrong-manifest' and info.name=='control/sealed.json':data=b'{"sha256":"other"}'
            info.size=len(data);new.addfile(info,io.BytesIO(data))
        if mode=='unsafe-member':new.addfile(tarfile.TarInfo('../not-allowed'))
    raw=revised.getvalue()
out.buffer.write(raw[:-4] if mode=='truncated' else raw);out.buffer.flush()
sys.exit(255 if mode=='failed-transfer' else 0)
'''


class Collector(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.tmp=Path(t.name)
        self.art=self.tmp/'local';self.art.mkdir(mode=0o700);self.archive=self.art/'results.tar.gz';self.report=self.art/'results-report.json'
        self.base=self.tmp/'remote';self.base.mkdir(mode=0o700)
        for n in ('logs','control','runs'):(self.base/n).mkdir(mode=0o700)
        self.ctl=self.base/'control';shutil.copyfile(collect.ART/'manifest.json',self.ctl/'manifest.json');dispatch.dump(self.ctl/'sealed.json',{'sha256':collect.PIN});(self.ctl/'queue.lock').touch(mode=0o600)
        self.live=dispatch.token(os.getpid());self.dead=self.live[:];self.dead[-1]-=1
        self.q=dict(state='FAILED',manifest=collect.PIN,supervisor=self.dead,detail='fixture failed',folds={f:{'state':'FAILED','exit':1,'worker':self.dead} for f in dispatch.FOLDS})
        self.dump();(self.base/'logs/G0.log').write_bytes(b'fixture diagnostic log\n');(self.base/'logs/escape').symlink_to(self.tmp/'ssh-options')
        (self.tmp/'ssh-options').write_text(json.dumps(collect.SSH[1:]));self.shim=self.tmp/'never-network.py';self.shim.write_text(LOOPBACK)
        self.stderr=self.tmp/'stderr';self.contacts=self.tmp/'contacts'

    def dump(self):dispatch.dump(self.ctl/'queue.json',self.q)

    def cli(self,mode='normal',local=False,fail_pinned=False):
        host=f"d=sys.modules['dispatch'];from pathlib import Path;d.BASE=Path({str(self.base)!r});d.owner_host=lambda:None\n"
        startup = ("\nimport result_report\ndef fail(*args,**kwargs):\n"
                   " assert (c.ART/'results.unverified.tar.gz').stat().st_size > 0\n"
                   " raise OSError('fixture: pinned interpreter startup failed')\n"
                   "result_report._run_pinned=fail\n") if fail_pinned else ''
        runner=(f"import sys;from pathlib import Path;sys.path.insert(0,{str(HERE)!r});import collect_results as c;"
                f"orig=c.bootstrap;c.bootstrap=lambda assets:orig(assets)+{host!r};c.ART=Path({str(self.art)!r});"
                f"c.SSH=[sys.executable,{str(self.shim)!r},{str(self.tmp)!r},{mode!r},*c.SSH[1:]];sys.argv=['collect_results.py']+{['--local'] if local else []!r};"
                + startup +
                "\ntry:sys.exit(c.main())\nexcept (ValueError,OSError) as e:sys.exit(str(e))")
        with self.stderr.open('ab') as err:p=subprocess.Popen([sys.executable,'-IB','-c',runner],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
        self.addCleanup(self.cleanup,p);return p

    def cleanup(self,p):
        if p.poll() is None:p.terminate()
        p.communicate(timeout=5)

    def seen(self,p,needle):
        end=time.monotonic()+10
        while needle not in self.stderr.read_text():
            self.assertIsNone(p.poll(),self.stderr.read_text());self.assertLess(time.monotonic(),end,self.stderr.read_text());time.sleep(.01)

    def result(self,p):
        stdout,_=p.communicate(timeout=15);return p.returncode,stdout.decode()

    def test_wait_and_fetch_exact_diagnostic_once_then_local(self):
        self.q.update(state='WORKERS_ACTIVE',supervisor=self.live);self.q['folds']['G0'].update(state='WORKER_SPAWNED',worker=self.live);self.dump()
        p=self.cli();self.seen(p,'WORKERS_ACTIVE; supervisor_alive=True; live_workers=1');self.assertFalse(self.archive.exists())
        self.q['state']='FAILED';self.dump();self.seen(p,'FAILED; supervisor_alive=True; live_workers=1');self.assertFalse(self.archive.exists())
        self.q['supervisor']=self.dead;self.dump();self.seen(p,'FAILED; supervisor_alive=False; live_workers=1');self.assertFalse(self.archive.exists())
        with (self.ctl/'queue.lock').open('rb') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX);self.q['folds']['G0'].update(state='FAILED',worker=self.dead);self.dump();self.seen(p,'FAILED; supervisor_alive=False; live_workers=0')
            self.assertIsNone(p.poll());self.assertNotIn('Collecting terminal',self.stderr.read_text())
        rc,out=self.result(p);self.assertEqual(rc,1,self.stderr.read_text());self.assertIn('diagnostic',out)
        self.assertEqual(json.loads(self.report.read_bytes())['state'],'NOT_PASSED');self.assertEqual(self.archive.stat().st_mode&0o777,0o600)
        self.assertFalse((self.art/'results.unverified.tar.gz').exists())
        with tarfile.open(self.archive,'r:gz') as f:
            self.assertEqual(f.extractfile('logs/G0.log').read(),b'fixture diagnostic log\n');self.assertNotIn('logs/escape',f.getnames());self.assertEqual(json.load(f.extractfile('control/queue.json')),self.q)
        original=self.archive.read_bytes();self.report.unlink()
        for local in (False,True):
            rc,out=self.result(self.cli(local=local));self.assertEqual(rc,1);self.assertIn('diagnostic',out);self.assertTrue(self.report.is_file())
        self.assertEqual(self.archive.read_bytes(),original);self.assertEqual(self.contacts.read_text(),'one\n')
        self.assertEqual(set(self.ctl.iterdir()),{self.ctl/n for n in ('queue.json','manifest.json','sealed.json','queue.lock')});self.assertEqual(list((self.base/'runs').iterdir()),[])

    def test_projected_interrupt_not_claimed_as_raw_queue(self):
        self.q['state']='WORKERS_ACTIVE';self.dump();rc,out=self.result(self.cli());self.assertEqual(rc,1,self.stderr.read_text());self.assertIn('diagnostic',out)
        self.assertIn('Collecting terminal live queue view: INTERRUPTED_INSPECT_ONLY',self.stderr.read_text());self.assertTrue(self.archive.is_file())
        with tarfile.open(self.archive,'r:gz') as f:self.assertEqual(json.load(f.extractfile('control/queue.json'))['state'],'WORKERS_ACTIVE')

    def test_transfer_failure_and_bad_gzip_never_published(self):
        for mode in ('truncated','failed-transfer','unsafe-member','wrong-manifest'):
            rc,_=self.result(self.cli(mode));self.assertNotEqual(rc,0);self.assertEqual(list(self.art.iterdir()),[])
        self.assertEqual(self.contacts.read_text().splitlines(),['one']*4)

    def test_missing_or_invalid_local_archive_never_connects(self):
        self.assertNotEqual(self.result(self.cli(local=True))[0],0);self.assertFalse(self.contacts.exists());self.assertEqual(list(self.art.iterdir()),[])
        self.archive.write_bytes(b'not an archive');self.assertNotEqual(self.result(self.cli())[0],0);self.assertFalse(self.contacts.exists());self.assertFalse(self.report.exists());self.assertEqual(self.archive.read_bytes(),b'not an archive')

    def test_foreign_scope_or_concurrent_publication_no_clobber(self):
        self.q['manifest']='f'*64;self.dump();self.assertNotEqual(self.result(self.cli())[0],0);self.assertEqual(list(self.art.iterdir()),[])
        self.q.update(manifest=collect.PIN,state='FAILED',supervisor=self.live);self.dump();p=self.cli();self.seen(p,'supervisor_alive=True')
        # This represents an independent legacy fetch which does not take our local lock.
        original=b'already published elsewhere';self.archive.write_bytes(original);self.q['supervisor']=self.dead;self.dump();self.assertNotEqual(self.result(p)[0],0)
        self.assertEqual(self.archive.read_bytes(),original);self.assertFalse(self.report.exists());self.assertEqual(self.contacts.read_text().splitlines(),['one','one'])

    def test_scientific_mismatch_quarantines_and_retries_offline(self):
        # Every content hash remains bound, but the published scientific assertion is wrong.
        # No runtime/error simulation: the real frozen receiver and local verifier see these files.
        from test_sclab3_result_report import fixture, emit
        import protocol as p
        from hashlib import sha256
        runs=self.base/'runs'
        self.q.update(state='PASSED',folds={f:fixture(self.base,f,i) for i,f in enumerate(p.FOLDS)})
        agg=p.aggregate(runs)
        summary=runs/'G0/summary.json';data=p.read(summary);data['cells']['hard']['metrics']['novel']['AP']+=1;emit(summary,data)
        digest=p.sha(summary);self.q['folds']['G0']['summary_sha256']=agg['folds']['G0']['sha256']=digest
        emit(runs/'aggregate.json',agg);self.q['aggregate_sha256']=p.sha(runs/'aggregate.json');self.dump()
        held=self.art/'results.unverified.tar.gz'
        self.assertEqual(self.result(self.cli())[0],2,self.stderr.read_text())
        self.assertEqual(set(self.art.iterdir()),{held},self.stderr.read_text())
        self.assertEqual(held.stat().st_mode&0o777,0o600);hashed=sha256(held.read_bytes()).hexdigest()
        for local in (True,False):
            self.assertEqual(self.result(self.cli(local=local))[0],2);self.assertEqual(set(self.art.iterdir()),{held})
            self.assertEqual(sha256(held.read_bytes()).hexdigest(),hashed)
        self.assertEqual(self.contacts.read_text(),'one\n')

    def test_validated_quarantine_promotion_is_local_without_copy(self):
        # A valid, tiny diagnostic in the quarantine path exercises successful offline publication.
        held=self.art/'results.unverified.tar.gz'
        with tarfile.open(held,'w:gz') as tar:
            for n in ('queue.json','sealed.json'):tar.add(self.ctl/n,arcname='control/'+n)
        held.chmod(0o600);rc,_=self.result(self.cli(local=True))
        self.assertEqual(rc,1,self.stderr.read_text());self.assertFalse(self.contacts.exists())
        self.assertTrue(os.path.samefile(held,self.archive));self.assertEqual(json.loads(self.report.read_bytes())['state'],'NOT_PASSED')

    def test_pinned_startup_error_preserves_raw_for_offline_retry(self):
        held=self.art/'results.unverified.tar.gz'
        rc,_=self.result(self.cli(fail_pinned=True));self.assertEqual(rc,2,self.stderr.read_text())
        self.assertIn('pinned interpreter startup failed',self.stderr.read_text());self.assertIn('--local',self.stderr.read_text())
        self.assertEqual(set(self.art.iterdir()),{held});self.assertEqual(held.stat().st_mode&0o777,0o600)
        original=held.read_bytes()
        self.assertEqual(self.result(self.cli(local=True))[0],1);self.assertEqual(self.contacts.read_text(),'one\n')
        self.assertEqual(held.read_bytes(),original);self.assertTrue(os.path.samefile(held,self.archive))
        self.assertEqual(json.loads(self.report.read_bytes())['state'],'NOT_PASSED')

    def test_generic_inner_receipt_error_is_not_transport_failure(self):
        # Sound archive structure and campaign scope; wrong queue digest for an actual fold receipt.
        (self.base/'runs/G0').mkdir()
        (self.base/'runs/G0/summary.json').write_bytes(b'{"gate":"passed"}')
        self.q['folds']['G0'].update(state='PASSED',exit=0,summary_sha256='f'*64);self.dump()
        held=self.art/'results.unverified.tar.gz'
        self.assertEqual(self.result(self.cli())[0],2,self.stderr.read_text())
        self.assertEqual(set(self.art.iterdir()),{held});original=held.read_bytes();self.assertIn('--local',self.stderr.read_text())
        self.assertEqual(self.result(self.cli(local=True))[0],2);self.assertEqual(set(self.art.iterdir()),{held})
        self.assertEqual(original,held.read_bytes());self.assertEqual(self.contacts.read_text(),'one\n')

    def test_existing_unrelated_report_never_overwritten(self):
        self.report.write_bytes(b'keep me')
        self.assertEqual(self.result(self.cli())[0],2)
        self.assertEqual(self.report.read_bytes(),b'keep me')
        self.assertTrue((self.art/'results.unverified.tar.gz').is_file())


if __name__=='__main__':unittest.main()
