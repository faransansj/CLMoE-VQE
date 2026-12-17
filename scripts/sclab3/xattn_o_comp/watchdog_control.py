"""Ordinary-user detached observer. No queue mutations, allocation calls or worker actions."""
import fcntl
import json
import os
from pathlib import Path
import secrets
import select
import stat
import subprocess
import sys
import tempfile
import time

import dispatch
from watchdog_evidence import observe
from wire import need, sha

PIN='18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
INTERVAL=60
LIMIT=1<<20


def directory(base,create):
    root=base/'logs'; dev=base.stat().st_dev
    for p in (root,root/'watchdog'):
        if p!=root and create:p.mkdir(mode=0o700,exist_ok=True)
        if not os.path.lexists(p):return None
        s=p.lstat();need(stat.S_ISDIR(s.st_mode) and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o700 and s.st_dev==dev,'expected private non-symlink observer path: '+str(p))
    return root/'watchdog'


def atomic(path,obj):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.sample-',delete=False) as f:
        try:json.dump(obj,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.replace(f.name,path)
        finally:
            if os.path.lexists(f.name):os.unlink(f.name)


def read_private(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd) as f:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and not s.st_mode&0o077 and s.st_size<=LIMIT,'invalid observer snapshot');return json.load(f)


def history(d,record):
    path=d/'events.jsonl';data=(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    need(len(data)<LIMIT,'oversized observer event')
    if path.exists() and path.lstat().st_size+len(data)>LIMIT:os.replace(path,d/'events.previous.jsonl')
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'ab') as f:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and s.st_nlink==1 and not s.st_mode&0o077,'invalid observer history');f.write(data)


def context():
    os.umask(0o077); dispatch.owner_host();base=dispatch.BASE;dispatch.enter(base)
    need(os.geteuid()==os.getuid()!=0,'ordinary account required')
    need(json.loads((base/'control/sealed.json').read_bytes()).get('sha256')==PIN and sha(base/'control/manifest.json')==PIN,'not the sealed authorized campaign')
    return base


def sample(base):
    q=dispatch.status(base);need(q.get('manifest',PIN)==PIN,'wrong queue manifest')
    return observe(base,q)


def emit(d,token,session,evidence):
    record={'observer_process':token,'session':session,'observed_ns':time.time_ns(),'observer_state':'STOPPED_TERMINAL' if evidence['terminal'] else 'OBSERVING','evidence':evidence}
    atomic(d/'latest.json',record);return record


def supervise(lock,pipe,session):
    """The child inherits the parent's open file description, so there is no unlock gap."""
    token=dispatch.token(os.getpid());previous=None;d=None
    try:
        base=context();d=directory(base,False);need(d and os.path.samestat(os.fstat(lock),(d/'observer.lock').lstat()),'observer lock replaced')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            evidence=sample(base);record=emit(d,token,session,evidence)
            if evidence!=previous:history(d,record);previous=evidence
            if pipe is not None:
                try:os.write(pipe,b'R')
                except BrokenPipeError:pass  # Operator disconnected; observe independently.
                os.close(pipe);pipe=None
            if evidence['terminal']:return
            time.sleep(INTERVAL)
    except Exception as exc:
        if d is not None:
            err={'observer_state':'OBSERVER_ERROR','observer_process':token,'session':session,'observed_ns':time.time_ns(),'error':f'{type(exc).__name__}: {exc}'[:768]};atomic(d/'latest.json',err);history(d,err)
        raise
    finally:
        if pipe is not None:os.close(pipe)
        os.close(lock)


def latest(d):
    if d is None:return None
    try:return read_private(d/'latest.json')
    except FileNotFoundError:return None


def status_view(base,d):
    snap=latest(d);tok=snap and snap.get('observer_process');alive=bool(tok and dispatch.alive(tok))
    return dict(observer_state=('NOT_ATTACHED' if snap is None else ('STOPPED_UNEXPECTEDLY' if snap['observer_state']=='OBSERVING' and not alive else snap['observer_state'])),observer_alive=alive,observer_pid=(tok[1] if tok else None),last_sample_ns=(snap['observed_ns'] if snap else None),observer_error=(snap.get('error') if snap else None),evidence=sample(base))


def start(base,d,worker):
    lock=os.open(d/'observer.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        s=os.fstat(lock);need(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and not s.st_mode&0o077 and s.st_nlink==1,'unsafe watchdog lock')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            # A concurrent launch may still be preparing its first sample.
            end=time.monotonic()+15
            while time.monotonic()<end:
                snap=latest(d)
                if snap and snap.get('observer_process') and dispatch.alive(snap['observer_process']):break
                time.sleep(.1)
            result=status_view(base,d);result['action']='EXISTING_OBSERVER' if result['observer_alive'] else 'LOCK_HELD_NOT_READY';return result
        evidence=sample(base)
        if evidence['terminal']:
            # A fast campaign can finish before first attachment. Keep its final observation without a daemon.
            prior=latest(d)
            if not prior or prior.get('evidence')!=evidence:
                record=emit(d,None,None,evidence);history(d,record)
            return dict(action='TERMINAL_NO_DAEMON',observer_alive=False,evidence=evidence)
        session=secrets.token_hex(16);rd,wr=os.pipe()
        try:
            # Child bootstrap and evidence source are supplied by value; no files under payload or science are touched.
            child_script=worker+f"sys.modules['watchdog_control'].supervise({lock},{wr},{session!r})\n"
            with (d/'observer.log').open('ab') as log:
                child=subprocess.Popen([sys.executable,'-ISB','-c',child_script],cwd=base,env={'PATH':'/usr/bin:/bin','LC_ALL':'C'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock,wr),start_new_session=True)
        finally:os.close(wr)
        try:ready=bool(select.select([rd],[],[],20)[0] and os.read(rd,1)==b'R')
        finally:os.close(rd)
        snap=latest(d);need(ready and snap and snap['session']==session and snap['observer_process'][1]==child.pid,'No confirmed watchdog first sample; inspect watchdog.py status / logs/watchdog/observer.log')
        result=status_view(base,d)
        need(result['observer_alive'] or result['evidence']['terminal'],'watchdog ended unexpectedly after first sample; inspect observer status')
        result['action']='TERMINAL_DURING_ATTACHMENT' if result['evidence']['terminal'] else 'ATTACHED';return result
    finally:os.close(lock)


def main(action,worker):
    base=context()
    if action=='follow':
        while True:
            result=status_view(base,directory(base,False))
            result['observed_ns']=time.time_ns()  # fresh queue view, not the detached observer's last_sample_ns
            print(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False),flush=True)
            if result['evidence']['terminal']:return
            time.sleep(INTERVAL)
    if action=='status':result=status_view(base,directory(base,False))
    elif action=='start':result=start(base,directory(base,True),worker)
    else:raise ValueError('unknown observer action')
    print(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False),flush=True)
