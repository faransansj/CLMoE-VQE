"""Embedded first phase on SCLAB3: authenticate ordinary host, admit, receive and detach."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import time

from dispatch import BASE, FOLDS, HEADROOM, HERE, device_report, dump, enter, owner_host, refusal, reserve, room, slots, status
from wire import need, receive


def start(base,mode):
    ctl=base/'control'; qp=ctl/'queue.json'; lock=(ctl/'queue.lock').open('a+b')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close(); raise ValueError('queue or fold is already active; use status, not another launch')
    try:
        if qp.exists():
            q=status(base)
            need(mode=='continue' and q['state']=='BLOCKED' and all(x['state'] in ('PENDING','PASSED') for x in q['folds'].values()),'duplicate/failed/interrupted campaign: use status; no automatic retry')
        last=qp.stat().st_mtime_ns if qp.exists() else 0
        with (base/'logs/queue.log').open('ab') as log:
            proc=subprocess.Popen(['/usr/bin/python3','-B',str(base/'payload'/(HERE+'dispatch.py')),str(lock.fileno())],cwd=base,env={'PATH':'/usr/bin:/bin','LC_ALL':'C','HOME':str(base/'cache')},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
    finally: lock.close()
    end=time.monotonic()+40
    while time.monotonic()<end:
        if qp.exists() and qp.stat().st_mtime_ns!=last:
            q=status(base)
            if q.get('initial_fill_complete') or q['state'] in ('BLOCKED','FAILED','PASSED','INTERRUPTED_INSPECT_ONLY'):
                print(json.dumps(q),flush=True); need(q['state'] not in ('BLOCKED','FAILED','INTERRUPTED_INSPECT_ONLY'),'dispatch refused; see detail above');return
        if proc.poll() is not None:raise ValueError('supervisor exited; use status/fetch for actual evidence')
        time.sleep(0.25)
    print(json.dumps({'state':'CHECKING_INITIAL_CAPACITY','supervisor_pid':proc.pid,'initial_fill_complete':False,'next':'status','latest':status(base)}),flush=True)


def fetch(base):
    q=status(base);need(q['state'] in ('PASSED','FAILED','BLOCKED','INTERRUPTED_INSPECT_ONLY') and not q.get('supervisor_alive') and not any(x.get('worker_alive') for x in q.get('folds',{}).values()),'collect after workers finish; status is available now')
    with tarfile.open(mode='w|gz',fileobj=sys.stdout.buffer) as out:
        for top in ('logs','runs','control'):
            for parent,dirs,files in os.walk(base/top,followlinks=False):
                dirs[:]=[n for n in dirs if not (Path(parent)/n).is_symlink()]
                for f in files:
                    p=Path(parent)/f
                    if (top=='control' and f not in ('sealed.json','queue.json')) or not stat.S_ISREG(p.lstat().st_mode):continue
                    out.add(p,arcname=str(p.relative_to(base)),recursive=False)


def main(mode,meta):
    os.umask(0o077); os.environ.update(PATH='/usr/bin:/bin',LC_ALL='C'); owner_host(); base=BASE
    if mode in ('status','fetch','continue'):
        if not os.path.lexists(base):
            need(mode=='status','no staged campaign');print('{"state":"NOT_STAGED"}');return
        enter(base)
        if mode=='status':print(json.dumps(status(base)));return
        if mode=='fetch':fetch(base);return
        need((base/'control/sealed.json').is_file(),'incomplete upload: no job submitted; inspect workspace with operator')
        report=device_report();need(report['ok'],refusal(report));start(base,mode);return
    need(mode=='launch','invalid operation')
    need(not os.path.lexists(base),'workspace already exists; use status, then continue only for sealed unattempted/blocked folds')
    report=device_report();need(report['ok'],refusal(report));need(slots(room(),0)>0,'need at least 48 GiB host RAM + 8 GiB headroom; no upload or training')
    total=meta['disk_bytes']+len(FOLDS)*meta['fold_budget']+HEADROOM
    need(shutil.disk_usage(base.parent).free>=total,f'need {total} free ext4 bytes for payload + five reserved outputs + headroom; no existing data touched')
    base.mkdir(mode=0o700);enter(base)
    for name in ('control','payload','runs','logs','tmp','cache'):(base/name).mkdir(mode=0o700)
    reserve(base,meta['fold_budget']);print('SEND_VERIFIED_PAYLOAD',flush=True)
    raw=receive(sys.stdin.buffer,base/'payload',meta['manifest_size'],meta['sha256'])
    actual=json.loads(raw);need(actual['fold_budget']==meta['fold_budget'],'sealed resource budget differs')
    (base/'control/manifest.json').write_bytes(raw)
    dump(base/'control/sealed.json',{**meta,'received_ns':time.time_ns()})
    start(base,mode)
