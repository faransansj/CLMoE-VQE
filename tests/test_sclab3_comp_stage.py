"""Local pipes + ext4/Btrfs anonymous files, never SSH or model execution."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]/'scripts/sclab3/xattn_o_comp'
sys.path.insert(0,str(HERE))
import stage, stage_receiver as sr, wire

GPU='GPU-00000001-0000-0000-0000-000000000000'
DENIED=dict(ok=False,rejected_gpus=[dict(uuid=GPU,name='NVIDIA L40S',minor=1,used_mib=17,util_pct=0,reasons=['graphics_unverified'],graphics_details={'proc_exe_permission_denied':['gdm']})])
GOOD=dict(ok=True,idle_l40s=[dict(uuid=GPU,minor=1,used_mib=17)],time_ns=42)


class Transport(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.tmp=Path(tmp.name);self.base=self.tmp/'private';self.root=self.tmp/'source';r=self.root
        (r/'a').mkdir(parents=True);(r/'a/one').write_bytes(b'authenticated-one');(r/'a/two').write_bytes(b'2'*12000);(r/'a/link').symlink_to('one')
        for n in ('allocation','dispatch','wire','receiver','preflight'):
            p=(HERE if n!='preflight' else HERE.parent/'xattn_o_v1')/(n+'.py');dest=r/p.relative_to(HERE.parents[2]);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        self.entries=wire.inventory(r,['a','scripts']);self.raw=wire.meta({'entries':self.entries,'fold_budget':4096});self.manifest=self.tmp/'manifest';self.manifest.write_bytes(self.raw);self.pin=hashlib.sha256(self.raw).hexdigest()

    def cmd(self,report=DENIED, *, post=None, mode='stage'):
        src=stage.bootstrap(self.root,json.loads(self.raw),len(self.raw));cut=src.index("try:sys.modules['stage_receiver']")
        shim=("s=sys.modules['stage_receiver'];d=sys.modules['dispatch'];r=sys.modules['receiver'];from pathlib import Path\n"
              f"s.BASE=r.BASE=d.BASE=Path({str(self.base)!r});s.owner_host=r.owner_host=lambda:None;s.PIN={self.pin!r};s.HEADROOM=d.HEADROOM=0;s.room=d.room=lambda:200*d.GIB\n"
              f"def scan(*,receipt):\n assert receipt({GPU!r},42) is False;return {report!r}\n"
              f"s.check=scan;s.device_report=r.device_report=lambda:{(report if post is None else post)!r}\n")
        if mode=='stage':body=src[cut:]
        elif mode=='expire':
            # First slot selection succeeds. Simulate receipt expiry on the second live scan,
            # after acquiring the device lock. A stale UUID must never reach Popen.
            body=(f"import os;os.umask(0o077);scans=iter([{GOOD!r},{DENIED!r}]);d.device_report=lambda:next(scans);"
                  "f=open(d.BASE/'control/queue.lock','a+b');d.supervise(d.BASE,f.fileno());print(d.status(d.BASE)['state'])")
        else:body=f"r.main({mode!r},{{}})"
        return [sys.executable,'-IB','-c',src[:cut]+shim+body]

    def send(self,report=DENIED,post=None):
        runner=(f"import sys;sys.path.insert(0,{str(HERE)!r});import stage,json;from pathlib import Path;"
                f"raw=Path({str(self.manifest)!r}).read_bytes();stage.stage({self.cmd(report,post=post)!r},Path({str(self.root)!r}),raw,json.loads(raw)['entries'])")
        return subprocess.run([sys.executable,'-IB','-c',runner],capture_output=True,timeout=15)

    def truncate(self):
        proc=subprocess.Popen(self.cmd(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertEqual(proc.stdout.readline(),b'SEND_MANIFEST\n');proc.stdin.write(self.raw);proc.stdin.flush();request=json.loads(proc.stdout.readline());self.assertEqual(request['verified_existing'],0)
        proc.stdin.write(b'authenticated-one'+b'22');proc.stdin.close();self.assertNotEqual(proc.wait(timeout=5),0);self.assertIn(b'Upload interrupted',proc.stderr.read());proc.stderr.close();proc.stdout.close()

    def test_truncation_skip_and_launch_gates(self):
        self.truncate();p=self.base/'payload/a/one';st=p.stat(); self.assertEqual((st.st_size,p.read_bytes()),(17,b'authenticated-one'));self.assertFalse((p.parent/'two').exists());self.assertFalse(list((self.base/'control').glob('reserve-*')))
        result=self.send();self.assertEqual(result.returncode,0,result.stderr);self.assertIn(b'1 members already verified',result.stderr)
        self.assertTrue(os.path.samestat(st,p.stat()));q=json.loads(result.stdout);self.assertEqual(q['state'],'STAGED_NOT_DISPATCHED');self.assertEqual(q['allocation_needed_for'],[GPU]);self.assertFalse(q['training_started']);self.assertEqual((p.parent/'two').read_bytes(),b'2'*12000);self.assertTrue((p.parent/'link').samefile(p))
        budget=list((self.base/'control').glob('reserve-*'));self.assertEqual(len(budget),5);self.assertTrue(all(x.stat().st_blocks*512>=4096 for x in budget))
        self.assertEqual(json.loads(subprocess.check_output(self.cmd(mode='status')))['state'],'STAGED_NOT_DISPATCHED')
        denied=subprocess.run(self.cmd(mode='continue'),capture_output=True);self.assertNotEqual(denied.returncode,0);self.assertFalse((self.base/'control/queue.json').exists())
        second=self.send();self.assertNotEqual(second.returncode,0);self.assertIn(b'Already sealed',second.stderr)
        self.assertEqual(subprocess.check_output(self.cmd(mode='expire')).strip(),b'BLOCKED');self.assertFalse(any((self.base/'runs').iterdir()));self.assertFalse(any((self.base/'logs').iterdir()));self.assertTrue(all(x.stat().st_size==4096 for x in budget))

    def test_live_legacy_foreign_sealed_or_corrupted_refusal(self):
        self.base.mkdir(mode=0o700);f=self.base/'legacy-transfer';f.write_bytes(b'unchanged');result=self.send();self.assertNotEqual(result.returncode,0);self.assertIn(b'legacy/unmarked',result.stderr);self.assertEqual(f.read_bytes(),b'unchanged');self.assertEqual(list(self.base.iterdir()),[f]);f.unlink();self.base.rmdir()
        # A live receiver holding the lock must beat a second identical command.
        with subprocess.Popen(self.cmd(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as first:
            self.assertEqual(first.stdout.readline(),b'SEND_MANIFEST\n');first.stdin.write(self.raw);first.stdin.flush();first.stdout.readline()
            second=self.send();self.assertNotEqual(second.returncode,0);self.assertIn(b'transfer is active',second.stderr);first.stdin.close();first.wait(timeout=5)
        for name in ('alien','runs/G0','logs/G0.log','control/queue.json','payload/foreign','control/sealed.json'):
            f=self.base/name;f.write_bytes(b'preserve');bad=self.send();self.assertNotEqual(bad.returncode,0);self.assertEqual(f.read_bytes(),b'preserve');f.unlink()
        f=self.base/'payload/a/one';f.write_bytes(b'x'*17);f.chmod(0o600)
        ns=self.entries['a/one']['mtime_ns'];os.utime(f,ns=(ns,ns))
        bad=self.send();self.assertNotEqual(bad.returncode,0);self.assertIn(b'member mismatch',bad.stderr);self.assertEqual(f.read_bytes(),b'x'*17)

    def test_preupload_rejections_and_existing_receipt(self):
        for override in ({'reasons':['graphics_unverified','compute_process']},{'name':'L40'},{'used_mib':65},{'util_pct':1},{'used_mib':None},{'graphics_details':{'proc_exe_io_error':['gdm']}},{'graphics_details':{'proc_exe_permission_denied':['unknown']}},{'graphics_details':{'proc_exe_permission_denied':['gdm'],'gpu_process_name_unknown':[]}}):
            row={**DENIED['rejected_gpus'][0],**override};result=self.send({'ok':False,'rejected_gpus':[row]});self.assertNotEqual(result.returncode,0);self.assertFalse(self.base.exists());self.assertIn(b'No directly eligible',result.stderr)
        result=self.send(post=GOOD);self.assertEqual(result.returncode,0,result.stderr);q=json.loads(result.stdout);self.assertEqual(q['state'],'STAGED_NOT_DISPATCHED');self.assertNotIn('allocation_needed_for',q);self.assertFalse((self.base/'control/queue.json').exists())

    def test_original_seal_and_checkout_unchanged(self):
        raw=(stage.ART/'manifest.json').read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),sr.PIN);entries=json.loads(raw)['entries']
        for name in ('allocation','dispatch','wire','receiver','operator_cli','preflight'):
            p=(HERE if name!='preflight' else HERE.parent/'xattn_o_v1')/(name+'.py');rel=p.relative_to(HERE.parents[2]);expected=entries[str(rel)]['sha256'];self.assertEqual(wire.sha(p),expected);self.assertEqual(wire.sha(stage.ART/'payload'/rel),expected)


if __name__=='__main__':unittest.main()
