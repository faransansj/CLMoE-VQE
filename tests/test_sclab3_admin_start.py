"""Local transport/queue fixtures only: never connect, invoke sudo, or run the scientific worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]/'scripts/sclab3/xattn_o_comp'
sys.path.insert(0,str(HERE))
import admin_flow as flow, admin_scope as scope, admin_start as cli

SIX='GPU-4ec29449-c0b1-1ec6-8641-2ef0dae0748e'


class AdminStart(unittest.TestCase):
    def test_shortlist_and_fresh_intersection(self):
        def gpu(uid,kind='',used='17 MiB',util='0 %'):
            return f'<gpu><uuid>{uid}</uuid><product_name>NVIDIA L40S</product_name><fb_memory_usage><used>{used}</used></fb_memory_usage><utilization><gpu_util>{util}</gpu_util></utilization><processes>{kind}</processes></gpu>'
        a,b,c,d,e=scope.APPROVED;g='<process_info><type>G</type><pid>123</pid><used_memory>6 MiB</used_memory><process_name>/usr/bin/gnome-shell</process_name></process_info>'
        xml='<r>'+gpu(a,g)+gpu(b,g.replace('>G<','>C+G<'))+gpu(c,used='90 MiB')+gpu(d,util='2 %')+gpu(e,g.replace('gnome-shell','unrecognized'))+gpu(SIX)+'</r>'
        self.assertEqual(flow.candidates(xml),(a,))
        with patch.object(scope,'grant',side_effect=[((a,),'good'),((a,),'changed'),ValueError('expired')]):
            scan=scope.restricted(lambda:{'ok':True,'idle_l40s':[{'uuid':SIX},{'uuid':a}]},(a,),'good')
            self.assertEqual(scan()['idle_l40s'],[{'uuid':a}]);self.assertFalse(scan()['ok']);self.assertFalse(scan()['ok'])

    def test_root_only_pinned_issuer(self):
        pinned=flow.checked_bytes(cli.ART/'payload/scripts/sclab3/xattn_o_comp/allocation.py'); path='/root/ours-comp-review.12345678';calls=[]
        def sudo(argv,**kw):
            calls.append((argv,kw));self.assertEqual(argv[0],'/usr/bin/sudo');self.assertNotIn('-S',argv)
            if '/usr/bin/mktemp' in argv:out=path+'\n'
            elif '/usr/bin/sha256sum' in argv:out=flow.ALLOC+'  '+path+'/allocation.py\n'
            else:out=None
            return subprocess.CompletedProcess(argv,0,out)
        with patch.object(flow.subprocess,'run',side_effect=sudo):
            flow.issue_verified(pinned,scope.APPROVED[:2]);self.assertRaises(ValueError,flow.issue_verified,pinned+b'x',scope.APPROVED[:2]);self.assertRaises(ValueError,flow.issue_verified,pinned,(SIX,))
        py=[cmd for cmd,_ in calls if '/usr/bin/python3' in cmd];self.assertEqual(len(py),1);self.assertEqual(py[0][-5:],['/usr/bin/python3','-ISB',path+'/allocation.py',*scope.APPROVED[:2]])
        self.assertEqual([kw['input'] for _,kw in calls if 'input' in kw],[pinned]);self.assertTrue(all('/bin/sh' not in cmd and 'campaign.py' not in str(cmd) and 'dispatch.py' not in str(cmd) for cmd,_ in calls))

    def test_official_cli_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td);base=tmp/'private';base.mkdir(mode=0o700);ctl=base/'control';ctl.mkdir();(ctl/'sealed.json').write_text(json.dumps({'sha256':flow.PIN,'fold_budget':4096}));shutil.copyfile(cli.ART/'manifest.json',ctl/'manifest.json')
            for n in ('tmp','runs','logs','cache'):(base/n).mkdir(mode=0o700)
            for i in range(5):(ctl/f'reserve-G{i}').write_bytes(b'0'*4096)
            for n in ('dispatch','allocation','wire','preflight'):
                src=(HERE if n!='preflight' else HERE.parent/'xattn_o_v1')/(n+'.py');dest=base/'payload'/src.relative_to(HERE.parents[2]);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
            worker=tmp/'fixture.py';worker.write_text("import os,json,sys;from pathlib import Path\na=sys.argv[1:];p=Path(a[a.index('--output')+1]);assert os.getuid()!=0\nif a[0]=='aggregate': p.write_text(json.dumps({'gate':'passed'}))\nelse:\n p.mkdir(); (p/'summary.json').write_text(json.dumps({'gate':'passed','fold':a[1]}));print('LOCAL FIXTURE: not training')\n")
            first=scope.APPROVED[0];ids=(first,); allowed=(ids,'test-grant');report=dict(ok=True,time_ns=100,idle_l40s=[dict(uuid=u,minor=i,used_mib=17) for u,i in [(SIX,6),(first,1)]])
            # Same private wrapper that production receiver.start spawns. Only replace our unavailable
            # host, receipt, telemetry and worker in the local child, not the original supervisor.
            sup=tmp/'super.py';sup.write_text(f"""import sys,os,runpy,time
from pathlib import Path
base=Path({str(base)!r});wrapper=Path(sys.argv[1]);sys.path[:0]=[str(base/'payload/scripts/sclab3/xattn_o_comp'),str(wrapper.parent)];import dispatch,admin_scope
dispatch.BASE=base;dispatch.owner_host=lambda:None;dispatch.device_report=lambda:{report!r};dispatch.room=lambda:300*dispatch.GIB
admin_scope.grant=lambda:{allowed!r};dispatch.science=lambda b,a:[sys.executable,{str(worker)!r},*map(str,a)];nap=time.sleep;dispatch.time.sleep=lambda n:nap(min(n,.03))
sys.argv=[str(wrapper),sys.argv[2]];runpy.run_path(str(wrapper),run_name='__main__')
""")
            shim=tmp/'transport.py';shim.write_text(f"""import sys,shlex
from pathlib import Path
assert '-tt' in sys.argv
code=shlex.split(sys.argv[-1])[-1];cut=code.index(\"try:sys.modules['admin_flow'].run(\");exec(code[:cut]);d=sys.modules['dispatch'];r=sys.modules['receiver'];f=sys.modules['admin_flow'];s=sys.modules['admin_scope'];base=Path({str(base)!r});d.BASE=r.BASE=base;d.owner_host=r.owner_host=lambda:None;d.device_report=lambda:{report!r};f.shortlist=lambda:{ids!r};f.grant=s.grant=lambda:{allowed!r}
mode=sys.argv[1]
def issue(code,ids):
 assert f.hashlib.sha256(code).hexdigest()==f.ALLOC and ids=={ids!r};(base/'issued-test').open('x').close()
 if mode=='deny':raise ValueError('fixture: denied admin auth')
f.issue_verified=issue
P=r.subprocess.Popen
def create(cmd,**kw):
 assert cmd[0]=='/usr/bin/python3' and str(base/'tmp') in cmd[2] and cmd[2].endswith('/dispatch.py');return P([sys.executable,'-B',{str(sup)!r},*cmd[2:]],**kw)
r.subprocess.Popen=create;exec(code[cut:])
""")
            def invoke(mode,flags=()):
                runner=(f'import sys;sys.path.insert(0,{str(HERE)!r});import admin_start as m;m.SSH=[sys.executable,{str(shim)!r},{mode!r},"-T"];sys.stdin.isatty=lambda:True;sys.stdout.isatty=lambda:True;sys.argv=["admin_start.py",*{flags!r}];sys.exit(m.main())')
                return subprocess.run([sys.executable,'-IB','-c',runner],capture_output=True,timeout=50)
            denied=invoke('deny');self.assertNotEqual(denied.returncode,0);self.assertIn(b'denied admin auth',denied.stderr);self.assertFalse((ctl/'queue.json').exists());self.assertFalse(any((base/'runs').iterdir()));(base/'issued-test').unlink()
            ok=invoke('ok');self.assertEqual(ok.returncode,0,ok.stderr.decode());self.assertTrue((base/'issued-test').exists())
            import time
            end=time.monotonic()+8
            while time.monotonic()<end:
                q=json.loads((ctl/'queue.json').read_text())
                if q['state'] in ('FAILED','PASSED','BLOCKED'):break
                time.sleep(.05)
            self.assertEqual(q['state'],'PASSED',(q,(base/'logs/queue.log').read_text()));self.assertEqual({r['uuid'] for r in q['folds'].values()},{first})
            before=(ctl/'queue.json').read_bytes();again=invoke('deny');self.assertEqual(again.returncode,0,again.stderr);self.assertIn(b'optimizer_step_confirmed": false',again.stdout);self.assertEqual(before,(ctl/'queue.json').read_bytes())
            self.assertTrue(all(not p.exists() for p in (base/'runs').glob('*/first-optimizer-step.json')))


if __name__=='__main__':unittest.main()
