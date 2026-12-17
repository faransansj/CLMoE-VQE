"""Ordinary-user SCLAB3 queue. One immutable campaign, five one-attempt folds."""
import fcntl
import json
import os
from pathlib import Path
import pwd
import shutil
import socket
import stat
import subprocess
import sys
import time

from allocation import BOOT, CAMPAIGN, accepted, identity
from wire import need, sha

if 'preflight' not in sys.modules:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xattn_o_v1'))
from preflight import check

BASE=Path('/data/midori')/CAMPAIGN
FOLDS=tuple('G'+str(i) for i in range(5))
GIB=1<<30
HEADROOM=17*GIB  # retain the original preflight's disk floor even after reserving outputs
RAM=48*GIB  # #2985408 native.sbatch request, not an estimate from instantaneous RSS
HERE='scripts/sclab3/xattn_o_comp/'


def dump(path,obj):
    tmp=path.with_suffix('.new'); tmp.write_text(json.dumps(obj,sort_keys=True)+'\n'); os.replace(tmp,path)


def owner_host():
    need(os.getuid()!=0 and pwd.getpwuid(os.getuid()).pw_name=='user' and socket.gethostname().split('.')[0]=='user-G5500-V7', 'requires documented SCLAB3 ordinary user')
    p=BASE.parent; d=p.parent; st=p.lstat()
    need(subprocess.check_output(['/usr/bin/findmnt','-rn','-o','TARGET,FSTYPE','-M',str(d)],text=True,timeout=5).split()==['/data','ext4'] and d.resolve()==d and p.resolve()==p and st.st_dev==d.stat().st_dev!=Path('/').stat().st_dev and stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and os.access(p,os.W_OK|os.X_OK),'expected real user-owned /data/midori on separate ext4')


def enter(base):
    fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd); need(s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o700 and s.st_dev==base.parent.stat().st_dev,'workspace must be owner-only 0700, on parent mount')
        os.fchdir(fd); need(Path.cwd()==base and os.path.samestat(os.stat('.'),base.lstat()),'workspace moved')
    finally: os.close(fd)


def room():
    text=Path('/proc/meminfo').read_text().splitlines(); return next(int(l.split()[1])*1024 for l in text if l.startswith('MemAvailable:'))


def device_report():
    return check(receipt=accepted)


def refusal(report):
    rows=report.get('rejected_gpus',[])
    text=json.dumps(rows,separators=(',',':'))
    if any('proc_exe_permission_denied' in r.get('graphics_details',{}) for r in rows):
        return ('No eligible GPU. For only the listed UUID(s) with solely display permission denial, ask the host administrator to independently verify the display identity and allocate an idle UUID using the reviewed allocation.py receipt (/run/'+CAMPAIGN+'-allocation.json; see operator notes). Do not use sudo or loosen checks. '+text)
    return 'No eligible GPU; coordinate an idle L40S with the operator. Rejections: '+text


def slots(avail,active):
    return max(0,(avail-8*GIB)//RAM-active)


def reserve(base,nbytes):
    need(shutil.disk_usage(base).free>=HEADROOM+len(FOLDS)*nbytes,'not enough ext4 space for five measured fold budgets plus 17 GiB')
    for fold in FOLDS:
        with (base/'control'/('reserve-'+fold)).open('xb') as f: os.posix_fallocate(f.fileno(),0,nbytes)


def worker_env(base,uuid=None):
    root=base/'payload'; cache=base/'cache'; tmp=base/'tmp'
    env=dict(PATH=str(root/'python/bin')+':/usr/bin:/bin',HOME=str(cache),TMPDIR=str(tmp),XDG_CACHE_HOME=str(cache),HF_HOME=str(cache/'hf'),MPLCONFIGDIR=str(cache/'mpl'),TORCH_HOME=str(cache/'torch'),TRITON_CACHE_DIR=str(cache/'triton'),CUDA_CACHE_PATH=str(cache/'cuda'),NLTK_DATA=str(root/'resources/nltk'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',LC_ALL='C.UTF-8',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid or '')
    return env


def science(base,args):
    root=base/'payload'; return [str(root/'python/bin/python3.10'),'-B',str(root/(HERE+'campaign.py')),*map(str,args)]


def token(pid):
    return [BOOT.read_text().strip(),*identity(pid)]


def alive(t):
    try:return token(t[1])==t and Path(f'/proc/{t[1]}/stat').read_text().rsplit(')',1)[1].split()[0] not in ('Z','X')
    except (OSError,ValueError,IndexError):return False


def status(base):
    p=base/'control/queue.json'
    if not p.is_file():return {'state':'STAGED_NOT_DISPATCHED' if (base/'control/sealed.json').exists() else 'INCOMPLETE_STAGING','training_confirmed':False}
    q=json.loads(p.read_text()); q['supervisor_alive']=alive(q['supervisor'])
    for fold,f in q['folds'].items():
        f.pop('argv',None)
        if f.get('worker'):
            f['pid']=f['worker'][1]; f['worker_alive']=alive(f.pop('worker'))
        evidence=base/'runs'/fold/'first-optimizer-step.json'
        try:
            step=json.loads(evidence.read_text())
            f['optimizer_step_confirmed']=(step.get('campaign')=='sclab3-nextqa-composition-warm-qv-cross-o-r8-a16-lr1e3-v1'
                and step.get('fold')==fold and step.get('completed_optimizer_steps')==1 and step.get('device_uuid')==f.get('uuid')
                and step.get('stage')==0 and step.get('task')=='CW' and step.get('population_sha256')==sha(evidence.parent/'population.json'))
        except (OSError,ValueError): f['optimizer_step_confirmed']=False
    if not q['supervisor_alive'] and q['state'] in ('DISPATCHING','WAITING','WORKERS_ACTIVE','AGGREGATING'): q['state']='INTERRUPTED_INSPECT_ONLY'
    return q


def supervise(base,guard):
    enter(base); ctl=base/'control'; seal=json.loads((ctl/'sealed.json').read_text()); qp=ctl/'queue.json'; run=base/'runs'
    q=json.loads(qp.read_text()) if qp.exists() else dict(folds={fold:{'state':'PENDING'} for fold in FOLDS},manifest=seal['sha256'])
    need(q['manifest']==seal['sha256'] and all(r['state'] in ('PENDING','PASSED') for r in q['folds'].values()),'previous attempt failed/interrupted; no replay permitted')
    need(any(r['state']=='PENDING' for r in q['folds'].values()),'all five folds already attempted')
    q.update(state='DISPATCHING',supervisor=token(os.getpid()),initial_fill_complete=False,detail=''); dump(qp,q); active={}
    try:
        while True:
            for fold,(proc,lock) in list(active.items()):
                rc=proc.poll()
                if rc is None: continue
                lock.close(); del active[fold]; r=q['folds'][fold]; path=run/fold/'summary.json'; summary={}
                if rc==0 and path.is_file():
                    try: summary=json.loads(path.read_text())
                    except (ValueError,OSError): pass
                ok=rc==0 and summary.get('gate')=='passed' and summary.get('fold')==fold
                r.update(state='PASSED' if ok else 'FAILED',exit=rc,ended_ns=time.time_ns(),summary_sha256=sha(path) if ok else None); dump(qp,q)
            pending=[f for f in FOLDS if q['folds'][f]['state']=='PENDING']
            if not pending and not active: break
            free_slots=slots(room(),len(active)); launched=False
            if pending and free_slots:
                report=device_report(); occupied={q['folds'][f]['uuid'] for f in active}
                for gpu in report.get('idle_l40s',[]):
                    if gpu['uuid'] in occupied:continue
                    fold=pending[0]; lock=(ctl/(gpu['uuid']+'.lock')).open('a+b')
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: lock.close(); continue
                    # Re-sample after acquiring our own cooperative lock, immediately before spawn.
                    fresh=device_report(); gpu=next((g for g in fresh.get('idle_l40s',[]) if g['uuid']==gpu['uuid']),None)
                    if gpu is None:lock.close();continue
                    need(not (run/fold).exists() and not (base/'logs'/(fold+'.log')).exists(),'existing attempt: '+fold)
                    rf=ctl/('reserve-'+fold); budget=seal['fold_budget']; need(rf.stat().st_size==budget,'fold reservation missing')
                    # Preserve free space for outstanding worker output. Pending folds retain physical reservations.
                    outstanding=sum(max(0,budget-sum(x.stat().st_blocks*512 for x in (run/f).rglob('*') if not x.is_symlink() and x.is_file())) for f in active)
                    if shutil.disk_usage(base).free < HEADROOM+outstanding: lock.close(); break
                    with rf.open('r+b') as f:f.truncate(0)
                    args=science(base,['fold',fold,'--assets',base/'payload','--output',run/fold]); r=q['folds'][fold]
                    r.update(state='LAUNCHING',uuid=gpu['uuid'],minor=gpu['minor'],admitted_ns=fresh['time_ns'],used_mib=gpu['used_mib'],argv=args,log='logs/'+fold+'.log'); dump(qp,q)
                    with (base/r['log']).open('xb') as out:
                        proc=subprocess.Popen(args,env=worker_env(base,gpu['uuid']),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),guard))
                    active[fold]=(proc,lock); r.update(state='WORKER_SPAWNED',worker=token(proc.pid),spawn_ns=time.time_ns()); dump(qp,q); launched=True; break
                if not launched and not active:
                    q['state']='BLOCKED'; q['detail']=refusal(report) if not report['ok'] else 'No unclaimed GPU/disk slot; pending folds untouched.'; dump(qp,q);return
            elif pending and not active:
                q.update(state='BLOCKED',detail='Needs >=56 GiB MemAvailable for the first fold.'); dump(qp,q);return
            if not launched: q['initial_fill_complete']=True
            q['state']='WORKERS_ACTIVE' if active else 'WAITING'; dump(qp,q)
            if not launched: time.sleep(5)
        if any(r['state']!='PASSED' for r in q['folds'].values()):
            q.update(state='FAILED',detail='See per-fold logfile and exit; no retry or aggregate.'); dump(qp,q); return
        q['state']='AGGREGATING'; dump(qp,q); p=run/'aggregate.json'; need(not p.exists(),'aggregate already exists')
        with (base/'logs/aggregate.log').open('xb') as log:
            rc=subprocess.call(science(base,['aggregate','--folds-root',run,'--output',p]),env=worker_env(base),stdout=log,stderr=subprocess.STDOUT)
        need(rc==0 and p.is_file() and json.loads(p.read_text()).get('gate')=='passed','aggregate certificate failed; inspect logs/aggregate.log')
        q.update(state='PASSED',aggregate_sha256=sha(p),ended_ns=time.time_ns()); dump(qp,q)
    except Exception as e:
        q.update(state='FAILED',detail=str(e)); dump(qp,q); raise


if __name__=='__main__':
    need(len(sys.argv)==2,'internal supervisor requires inherited lock'); owner_host(); supervise(BASE,int(sys.argv[1]))
