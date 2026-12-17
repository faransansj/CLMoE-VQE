"""Interactive SCLAB3 user workflow. Privileged subprocesses only publish an allocation receipt."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import dispatch
import receiver
from admin_scope import APPROVED, grant, restricted
from wire import need, sha

PIN='18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
ALLOC='002329b4cebbb38d663b67541388d15d178aeced97f286b2e16e937bdc04dd9e'
HANDOFF='artifacts/sclab3/xattn-o-comp-20261130/administrator-handoff.md'
SAFE={'PATH':'/usr/sbin:/usr/bin:/sbin:/bin','LC_ALL':'C'}


def candidates(xml):
    # This is only a shortlist FOR the privileged executable verifier; never an admission decision.
    seen=set();choices=set()
    for g in ET.fromstring(xml).findall('gpu'):
        uid=g.findtext('uuid')
        if uid not in APPROVED:continue
        need(uid not in seen,'ambiguous UUID');seen.add(uid)
        p=g.find('processes');used=re.fullmatch(r'(\d+) MiB',g.findtext('fb_memory_usage/used',''))
        if (g.findtext('product_name') not in ('L40S','NVIDIA L40S') or not used or int(used[1])>64
                or g.findtext('utilization/gpu_util')!='0 %' or p is None or (p.text or '').strip()):continue
        if all(i.tag=='process_info' and i.findtext('type')=='G' and i.findtext('process_name')=='/usr/bin/gnome-shell'
               and re.fullmatch(r'[1-9][0-9]*',i.findtext('pid','')) and re.fullmatch(r'(?:[0-9]|1[0-6]) MiB',i.findtext('used_memory','')) for i in p):choices.add(uid)
    return tuple(u for u in APPROVED if u in choices)


def shortlist():
    return candidates(subprocess.check_output(['/usr/bin/nvidia-smi','-q','-x'],stdin=subprocess.DEVNULL,env=SAFE,timeout=25))


def checked_bytes(p):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_size==4851,'unexpected verifier type or length');b=f.read(4852)
    need(len(b)==4851 and hashlib.sha256(b).hexdigest()==ALLOC,'allocation verifier hash mismatch')
    return b


def issue_verified(code,ids):
    need(ids and tuple(u for u in APPROVED if u in ids)==ids and hashlib.sha256(code).hexdigest()==ALLOC,'invalid attestation input')
    sudo=['/usr/bin/sudo','-H','-u','root','--']
    def privileged(args,**kw):
        # No -S/askpass, password pipe, environment-supplied command, or privileged shell/interpreter string.
        return subprocess.run(sudo+args,env=SAFE,cwd='/',check=True,**kw)
    print('SCLAB3: existing administrator authentication for allocation only. No root training or policy changes.',flush=True)
    reviewed=None
    try:
        d=privileged(['/usr/bin/mktemp','-d','/root/ours-comp-review.XXXXXXXX'],stdout=subprocess.PIPE,text=True).stdout.strip()
        need(re.fullmatch(r'/root/ours-comp-review\.[a-zA-Z0-9]{8}',d),'unexpected private directory');reviewed=d+'/allocation.py'
        privileged(['/usr/bin/tee','--',reviewed],input=code,stdout=subprocess.DEVNULL)  # only the verifier bytes go to tee; sudo reads its terminal
        got=privileged(['/usr/bin/sha256sum','--',reviewed],stdout=subprocess.PIPE,text=True).stdout.strip()
        need(got==ALLOC+'  '+reviewed,'root-private verifier hash mismatch; refusing execution')
        privileged(['/usr/bin/python3','-ISB',reviewed,*ids],stdin=subprocess.DEVNULL)
    except (FileNotFoundError,subprocess.CalledProcessError) as exc:
        raise ValueError('Administrative authentication, file verification or live device attestation failed. No continuation. If this login has no existing admin rights, use the separate root-session procedure: '+HANDOFF) from exc
    finally:
        if reviewed:
            # Only our fresh root-owned verifier and now-empty directory. Do not prompt for cleanup privileges.
            for cmd in (['/usr/bin/unlink',reviewed],['/usr/bin/rmdir',d]):
                if subprocess.run(['/usr/bin/sudo','-n','-H','-u','root','--',*cmd],env=SAFE,cwd='/',stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
                    print('Administrator may retain/remove this private review directory: '+d,file=sys.stderr);break


def allowed_state(base):
    q=dispatch.status(base)
    if q['state']=='STAGED_NOT_DISPATCHED':return True
    if q['state']=='BLOCKED' and not q.get('supervisor_alive') and all(f['state'] in ('PENDING','PASSED') for f in q['folds'].values()):return True
    print(json.dumps(q),flush=True);return False


def private_dispatch(base,scope_source,ids,digest):
    # Frozen receiver.start() spawns a file named dispatch.py with the held queue lock FD.
    # Redirect only its bootstrap path (NOT dispatch.HERE, which identifies the science executable).
    tmp=base/'tmp';s=tmp.lstat();need(stat.S_ISDIR(s.st_mode) and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o700,'unsafe private tmp')
    work=Path(tempfile.mkdtemp(prefix='admin-admission-',dir=tmp));(work/'admin_scope.py').write_text(scope_source)
    source=("import os,sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0,{str(base/'payload'/dispatch.HERE)!r})\nimport dispatch\nfrom admin_scope import restricted\n"
            "dispatch.owner_host()\n"
            f"dispatch.device_report=restricted(dispatch.device_report,{ids!r},{digest!r})\n"
            "dispatch.supervise(dispatch.BASE,int(sys.argv[1]))\n")
    (work/'dispatch.py').write_text(source)
    receiver.HERE=str(work)+'/'
    receiver.device_report=restricted(dispatch.device_report,ids,digest)


def run(scope_source,existing=False):
    os.umask(0o077);os.environ.update(SAFE);dispatch.owner_host();base=dispatch.BASE;dispatch.enter(base)
    need(os.getuid()==os.geteuid()!=0,'ordinary SCLAB3 user required')
    if not allowed_state(base):return
    ctl=base/'control';seal=json.loads((ctl/'sealed.json').read_text());mp=ctl/'manifest.json'
    need(seal.get('sha256')==PIN and sha(mp)==PIN,'wrong campaign or manifest; no administrative action')
    code_dir=base/'payload'/dispatch.HERE; manifest=json.loads(mp.read_bytes())['entries']; payload=base/'payload'
    for p in [code_dir/n for n in ('dispatch.py','allocation.py','wire.py')]+[code_dir.parent/'xattn_o_v1/preflight.py']:
        need(sha(p)==manifest[str(p.relative_to(payload))]['sha256'],'changed sealed bootstrap: '+p.name)
    code=checked_bytes(code_dir/'allocation.py')
    # Serialize the whole human workflow. Also hold the frozen admission lock WHILE issuing the
    # receipt so an active legacy worker never has its allocation replaced. receiver re-acquires it.
    fd=os.open('.',os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'action':'Another operator owns the handoff; no action taken.','status':dispatch.status(base)}));return
        lock=os.open(ctl/'queue.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            st=os.fstat(lock);need(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1,'unsafe queue lock')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print(json.dumps({'action':'Queue is locked; no restart or attestation.','status':dispatch.status(base)}));return
            if not allowed_state(base):return
            if existing:  # only when the administrator explicitly requests consumption of a manual receipt
                ids,digest=grant()
            else:
                ids=shortlist();need(ids,'None of the five authorized UUIDs currently qualifies for attestation; no job started.')
                issue_verified(code,ids);covered,digest=grant();need(covered==ids,'issuer receipt does not match selected UUIDs')
            private_dispatch(base,scope_source,ids,digest)
        finally:os.close(lock)
        try:receiver.main('continue',{})
        except (ValueError,RuntimeError):
            print(json.dumps({'status':dispatch.status(base)}),flush=True);raise
        # Once the queue spawned, give real first-step receipts a short window; never infer one from a PID.
        end=time.monotonic()+20
        while True:
            q=dispatch.status(base)
            launched=[r for r in q.get('folds',{}).values() if r.get('worker_alive')]
            if not launched or any(r.get('optimizer_step_confirmed') for r in launched) or time.monotonic()>=end:break
            time.sleep(1)
        print(json.dumps({'status':q,'next':'operator_cli.py status'}),flush=True)
    finally:os.close(fd)
