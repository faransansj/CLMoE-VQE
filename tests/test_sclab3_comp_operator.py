"""Local control-plane smoke: real child processes, no SSH, NVIDIA driver, or experiment."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parents[1]/'scripts/sclab3/xattn_o_comp'
sys.path.insert(0,str(HERE))
import allocation, dispatch, operator_cli, preflight, receiver, wire


class Operator(unittest.TestCase):
    def test_permission_receipt_cannot_mask_compute_or_other_graphics_failures(self):
        proc=ET.fromstring('<processes><process_info><type>G</type><pid>42</pid><used_memory>6 MiB</used_memory><process_name>/usr/bin/gnome-shell</process_name></process_info></processes>')
        with patch.object(preflight,'_shell_error',return_value='proc_exe_permission_denied'):
            self.assertIn('graphics_unverified',preflight._process_reasons(proc)[0]); self.assertEqual(preflight._process_reasons(proc,uuid='a',receipt=lambda u,p:(u,p)==('a',42))[0],set())
            self.assertIn('graphics_unverified',preflight._process_reasons(proc,uuid='b',receipt=lambda u,p:u=='a')[0])
            proc.append(ET.fromstring('<process_info><type>C+G</type></process_info>')); self.assertIn('compute_process',preflight._process_reasons(proc,receipt=lambda *x:True)[0]);proc.remove(proc[-1])
        with patch.object(preflight,'_shell_error',return_value='live_inode_mismatch'):
            self.assertIn('graphics_unverified',preflight._process_reasons(proc,receipt=lambda *x:True)[0])
        with tempfile.TemporaryDirectory() as td,patch.object(allocation,'RECEIPT',Path(td)/'assignment'):
            allocation.RECEIPT.write_text('{}');self.assertFalse(allocation.accepted('a',os.getpid()))

    def test_receipt_scope_expiry_process_identity(self):
        with tempfile.TemporaryDirectory() as td,patch.object(allocation,'RECEIPT',Path(td)/'assignment'):
            now=time.monotonic(); pid=404; dev='GPU-specific'; proc=[pid,os.getuid()+1,500]
            r=dict(campaign=allocation.CAMPAIGN,user='user',devices={dev:[proc]},issued=now-1,expires=now+59,boot=allocation.BOOT.read_text().strip())
            allocation.RECEIPT.write_text(json.dumps(r))
            attrs=SimpleNamespace(st_uid=0,st_mode=0o100644,st_size=allocation.RECEIPT.stat().st_size)
            with patch.object(allocation.os,'fstat',return_value=attrs),patch.object(allocation,'identity',return_value=proc):
                self.assertTrue(allocation.accepted(dev,pid));self.assertFalse(allocation.accepted(dev+'x',pid))
                with patch.object(allocation,'identity',return_value=[pid,proc[1],501]): self.assertFalse(allocation.accepted(dev,pid))
                with patch.object(allocation.time,'monotonic',return_value=now+60): self.assertFalse(allocation.accepted(dev,pid))
                attrs.st_mode|=0o020;self.assertFalse(allocation.accepted(dev,pid))

    def test_failed_fold_never_replayed(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);(base/'control').mkdir(); dispatch.dump(base/'control/queue.json',dict(state='FAILED',supervisor=dispatch.token(os.getpid()),folds={'G0':{'state':'FAILED'}}))
            with self.assertRaisesRegex(ValueError,'no automatic retry'):receiver.start(base,'continue')

    def test_actual_cli_with_local_transport(self):
        with tempfile.TemporaryDirectory() as td:
            art=Path(td);root=art/'payload';dest=art/'delivered';dest.mkdir()
            for p in [HERE.parent/'xattn_o_v1/preflight.py',*(HERE/n for n in ('wire.py','allocation.py','dispatch.py','receiver.py','operator_cli.py'))]:
                f=root/p.relative_to(HERE.parents[2]);f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(p.read_bytes())
            entries=wire.inventory(root,['scripts']);(art/'manifest.json').write_bytes(wire.meta(dict(entries=entries,fold_budget=4096)))
            shim=art/'loopback.py'
            shim.write_text("import shlex,sys; code=shlex.split(sys.argv[-1])[-1]; pos=code.rindex(\"sys.modules['receiver'].main(\");"
                "exec(code[:pos]);from pathlib import Path\n"
                "def loop(mode,header):\n print('SEND_VERIFIED_PAYLOAD',flush=True)\n"
                f" sys.modules['wire'].receive(sys.stdin.buffer,Path({str(dest)!r}),header['manifest_size'],header['sha256']);print('LOOPBACK VERIFIED')\n"
                "sys.modules['receiver'].main=loop;exec(code[pos:])")
            runner=f"import sys;sys.path.insert(0,{str(HERE)!r});import operator_cli as c;from pathlib import Path;c.ART=Path({str(art)!r});c.SSH=[sys.executable,{str(shim)!r}];sys.argv=['operator_cli','launch'];c.main()"
            result=subprocess.run([sys.executable,'-IB','-c',runner],capture_output=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn(b'LOOPBACK VERIFIED',result.stdout)
            self.assertEqual((dest/HERE.relative_to(HERE.parents[2])/'dispatch.py').read_bytes(),(HERE/'dispatch.py').read_bytes())

    def test_disk_and_ram_bounds(self):
        self.assertEqual([dispatch.slots(n*dispatch.GIB,1) for n in (48,56,104,152)],[0,0,1,2]);
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'control').mkdir()
            with self.assertRaisesRegex(ValueError,'space'):dispatch.reserve(p,1<<62)
            self.assertFalse(any((p/'control').iterdir()))

    def test_transport_refuses_modified_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'a').mkdir();(p/'a/file').write_bytes(b'data');raw=wire.meta({'entries':wire.inventory(p,['a'])});dest=p/'unpacked';dest.mkdir()
            with self.assertRaisesRegex(ValueError,'corrupt'):wire.receive(io.BytesIO(raw+b'nope'),dest,len(raw),hashlib.sha256(raw).hexdigest())

    def test_end_to_end_local_queue_transport(self):
        # Exercise the same SSH payload, receiver, detach, two-slot dispatch, backlog, status and retrieval.
        # Override only external host, GPU, real interpreter/worker and resource measurements in this fixture.
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);base=tmp/'private';local=tmp/'inputs';local.mkdir();(local/'assets').mkdir();(local/'assets/input').write_text('fixture')
            (local/'assets/alias').symlink_to('input'); worker=tmp/'worker.py'
            worker.write_text('''import json,os,sys,time\nfrom pathlib import Path\na=sys.argv[1:];p=Path(a[a.index("--output")+1]);\nif a[0]=="aggregate":\n assert all((p.parent/("G"+str(i))/"summary.json").exists() for i in range(5));p.write_text(json.dumps({"gate":"passed"}));raise SystemExit\np.mkdir(); f=a[1]; time.sleep(.8); (p/"summary.json").write_text(json.dumps({"gate":"passed","fold":f}));print("local test child",f)\n''')
            guard = tmp/'supervisor.py'
            devices=[{'minor':i,'uuid':'GPU-%08d-0000-0000-0000-000000000000'%i,'used_mib':17} for i in (1,2)]
            setup=f"import sys,os,time;from pathlib import Path;sys.path.insert(0,{str(HERE)!r});import dispatch;dispatch.BASE=Path({str(base)!r});dispatch.room=lambda:300*dispatch.GIB;dispatch.device_report=lambda:dict(ok=True,idle_l40s={devices!r},time_ns=time.time_ns());dispatch.science=lambda b,a:[{sys.executable!r},{str(worker)!r},*map(str,a)];"
            guard.write_text(setup+"dispatch.supervise(dispatch.BASE,int(sys.argv[1]))")
            entries=wire.inventory(local,['assets']);raw=wire.meta(dict(fold_budget=4096,entries=entries));header=dict(manifest_size=len(raw),sha256=hashlib.sha256(raw).hexdigest(),disk_bytes=16384,fold_budget=4096)
            def command(op):
                code=operator_cli.bootstrap(op,header); last=code.rindex("sys.modules['receiver'].main(")
                shim=("r=sys.modules['receiver'];d=sys.modules['dispatch'];from pathlib import Path;import subprocess,time;"+
                      f"r.BASE=Path({str(base)!r});r.owner_host=lambda:None;r.room=lambda:300*d.GIB;r.device_report=lambda:dict(ok=True,idle_l40s={devices!r},time_ns=time.time_ns());"+
                      f"original=subprocess.Popen;subprocess.Popen=lambda cmd,**kw:original([{sys.executable!r},{str(guard)!r},cmd[-1]],**kw)\n")
                return [sys.executable,'-IB','-c',code[:last]+shim+code[last:]]
            packet=io.BytesIO();wire.send(packet,local,raw)
            start=subprocess.run(command('launch'),input=packet.getvalue(),capture_output=True,timeout=20);self.assertEqual(start.returncode,0,start.stderr);lines=start.stdout.splitlines();self.assertEqual(lines[0],b'SEND_VERIFIED_PAYLOAD');first=json.loads(lines[1]);self.assertTrue(first['initial_fill_complete']);self.assertEqual(sum('pid' in r for r in first['folds'].values()),2)
            self.assertTrue(all(not r['optimizer_step_confirmed'] for r in first['folds'].values()));self.assertEqual((base/'payload/assets/alias').read_text(),'fixture')
            duplicate=subprocess.run(command('launch'),capture_output=True);self.assertNotEqual(duplicate.returncode,0);self.assertNotIn(b'SEND_VERIFIED_PAYLOAD',duplicate.stdout)
            end=time.monotonic()+35
            while time.monotonic()<end:
                cur=json.loads(subprocess.check_output(command('status')))
                if cur['state']=='PASSED':break
                time.sleep(.25)
            self.assertEqual(cur['state'],'PASSED',cur);rows=list(cur['folds'].values());self.assertEqual({r['state'] for r in rows},{'PASSED'});self.assertEqual(len({r['pid'] for r in rows}),5)
            for i,r in enumerate(rows):
                for later in rows[i+1:]:
                    if r['uuid']==later['uuid']:self.assertLessEqual(r['ended_ns'],later['spawn_ns'])
            # By now the detached process may be an unreaped zombie when run in a container.
            self.assertNotEqual(subprocess.run(command('continue'),capture_output=True).returncode,0)
            archive=subprocess.run(command('fetch'),capture_output=True);self.assertEqual(archive.returncode,0,archive.stderr)
            with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as t:self.assertIn('runs/aggregate.json',t.getnames());self.assertNotIn('payload/assets/input',t.getnames())


if __name__=='__main__':unittest.main()
