"""User-operated admission/status for exactly one SCLAB3 VQAv2 full run. No retry queue."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import resource
import socket
import stat
import subprocess
import sys
import time
import traceback

CAMPAIGN = 'ours-vqa-rank16-66666-v1'
WORK = Path('/data/midori') / CAMPAIGN
BUNDLE = WORK / 'bundle'
RUN = Path('run')  # relative to the pinned work directory
STATE = RUN / 'admission.json'
PAYLOAD = WORK.parent / 'ours-xattn-o-comp-6666-v1/payload'
PYTHON = PAYLOAD / 'python/bin/python3.10'
GIB = 1 << 30
# 48 GiB original training job and 8 GiB left to the host; leave 17 GiB on ext4
# after a separate 8 GiB output/temporary-file allowance. Neither is a reservation.
RAM_FLOOR = 56 * GIB
DISK_FLOOR = 25 * GIB


def require(test, reason):
    if not test:
        raise ValueError(reason)


def owned(path, kind):
    s = path.lstat()
    require(kind(s.st_mode) and s.st_uid == os.getuid() and not s.st_mode & 0o022,
            'Not a protected ordinary-user file/directory: ' + str(path))
    return s


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    owned(path, stat.S_ISREG)
    with path.open() as f:
        return json.load(f)


def enter():
    require(os.geteuid() == os.getuid() != 0 and pwd.getpwuid(os.getuid()).pw_name == 'user'
            and socket.gethostname().split('.')[0] == 'user-G5500-V7', 'Requires documented ordinary SCLAB3 user/host')
    require(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
            and Path(__file__) == BUNDLE / 'remote.py', 'Use /usr/bin/python3 -IB at the fixed staged path')
    data = Path('/data'); parent = WORK.parent
    mount = subprocess.check_output(['/usr/bin/findmnt','-rn','-M','/data','-o','TARGET,FSTYPE'],text=True,timeout=5).split()
    require(mount == ['/data','ext4'] and WORK.resolve(strict=True) == WORK and parent.stat().st_uid == os.getuid()
            and data.stat().st_dev != Path('/').stat().st_dev and parent.stat().st_dev == data.stat().st_dev,
            'Requires real user-owned /data/midori on separate ext4')
    fd = os.open(WORK, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    s = os.fstat(fd)
    require(s.st_uid == os.getuid() and stat.S_IMODE(s.st_mode) == 0o700 and s.st_dev == data.stat().st_dev,
            'Expected owner-only 0700 work directory on /data')
    os.fchdir(fd)
    require(os.path.samestat(s, WORK.lstat()), 'Workspace moved')
    owned(Path('bundle'), stat.S_ISDIR)
    seal = read(Path('sealed.json')); sums = Path('bundle/SHA256SUMS')
    owned(sums, stat.S_ISREG)
    require(seal['campaign'] == CAMPAIGN and seal['manifest_sha256'] == sha(sums), 'Missing or mismatched campaign seal')
    return fd, seal['manifest_sha256']


def load_guard():
    # -I deliberately removes script-directory imports. Check local code entries
    # against the staging manifest before importing them into isolated system Python.
    names = {'allocation.py','preflight.py','remote.py','assets.py','science.py'}
    found = set()
    for line in Path('bundle/SHA256SUMS').read_text().splitlines():
        digest, name = line.split(None, 1)
        name = str(Path(name.removeprefix('*')))
        if name in names:
            path = Path('bundle') / name
            owned(path, stat.S_ISREG)
            require(name not in found and digest == sha(path), 'Mismatched sealed code: ' + name)
            found.add(name)
    require(found == names, 'Sealed controls or science entries missing')
    sys.path.insert(0, str(BUNDLE))
    import allocation
    return allocation


def room():
    fs = os.statvfs('.')
    disk = fs.f_bavail * fs.f_frsize
    match = re.search(r'^MemAvailable:\s+(\d+) kB$', Path('/proc/meminfo').read_text(), re.M)
    ram = int(match[1]) * 1024 if match else 0
    require(disk >= DISK_FLOOR and ram >= RAM_FLOOR,
            f'Need 25 GiB free on /data and 56 GiB MemAvailable; observed {disk/GIB:.2f} and {ram/GIB:.2f} GiB')
    require(os.path.samestat(Path('.').stat(), WORK.lstat()) and WORK.resolve(strict=True) == WORK, 'Workspace moved')
    require(PYTHON.resolve(strict=True) == PYTHON and os.access(PYTHON, os.X_OK)
            and (PAYLOAD / 'site').is_dir(), 'Expected fixed preexisting native Python and site directory')
    owned(PYTHON, stat.S_ISREG)
    require(sha(PYTHON) == '6d68b9499af6dba04dcdcf3134954100b72be475e0a359142a8de5218f20d75a',
            'Native CPython executable differs from the audited package')
    return dict(available_disk_bytes=disk, available_ram_bytes=ram)


def publish(row):
    temp = STATE.with_suffix('.new')
    with temp.open('x') as f:
        json.dump(row, f, sort_keys=True, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, STATE)


def token(pid, guard):
    uid, ticks, state = guard.proc_identity(pid)
    require(uid == os.getuid() and state not in ('Z','X'), 'Process not live under ordinary user')
    return dict(pid=pid, start_ticks=ticks, boot_id=guard.BOOT.read_text().strip())


def alive(saved, guard):
    try:
        return token(saved['pid'], guard) == saved
    except (OSError, ValueError, KeyError, IndexError):
        return False


def live_run_processes(supervisor, guard):
    # torchrun may start another session. Include native children with a cwd or
    # log under this unique run even if their original supervisor was killed.
    if supervisor['boot_id'] != guard.BOOT.read_text().strip():
        return False
    sid = supervisor['pid']
    root = WORK / RUN
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or proc.name == str(os.getpid()):
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            fields = (proc/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0] in ('Z','X') or int(fields[19]) < supervisor['start_ticks']:
                continue
            if int(fields[3]) == sid:
                return True
            for link in ('cwd','fd/1','fd/2'):
                try:
                    if Path(os.readlink(proc/link)).is_relative_to(root):
                        return True
                except (FileNotFoundError, PermissionError):
                    continue
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def stepped():
    try:
        return read(RUN/'first-optimizer-step.json')['optimizer_step_confirmed'] is True
    except (FileNotFoundError, KeyError, ValueError):
        return False


def status(guard):
    if not os.path.lexists(RUN):
        return dict(state='STAGED_NOT_DISPATCHED',optimizer_step_confirmed=False)
    owned(RUN, stat.S_ISDIR)
    if not os.path.lexists(STATE):
        active = locked()
        return dict(state='ADMITTED' if active else 'INTERRUPTED',optimizer_step_confirmed=False,
                    worker_alive=False, supervisor_alive=False, session_alive=active,
                    detail='Work/run claimed; no recorded worker. Never retry.')
    row = read(STATE)
    row['optimizer_step_confirmed'] = stepped()
    row['worker_alive'] = bool(row.get('worker')) and alive(row['worker'],guard)
    row['supervisor_alive'] = bool(row.get('supervisor')) and alive(row['supervisor'],guard)
    row['session_alive'] = (row['supervisor_alive'] or row['worker_alive']
                            or live_run_processes(row['supervisor'],guard))
    if row['state'] in ('ADMITTED','WORKER_SPAWNED'):
        if not row['supervisor_alive']:
            row['state'] = 'INTERRUPTED'
        elif row['state'] == 'WORKER_SPAWNED' and row['optimizer_step_confirmed']:
            row['state'] = 'TRAINING_CONFIRMED'
    elif row['state'] == 'PASSED':
        try:
            require(row.get('exit_code') == 0 and row['validation'] == validate(), 'Completion evidence changed')
        except (OSError, KeyError, TypeError, ValueError) as error:
            row.update(state='FAILED',detail='Cannot authenticate recorded pass: ' + str(error))
    return row


def locked():
    fd = os.open('.', os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


def environment(uuid):
    home = WORK / RUN / 'home'; home.mkdir(mode=0o700)
    tmp = WORK / RUN / 'tmp'; tmp.mkdir(mode=0o700)
    cache = home / '.cache'; cache.mkdir(mode=0o700)
    return dict(PATH=str(PYTHON.parent)+':/usr/bin:/bin',HOME=str(home),TMPDIR=str(tmp),XDG_CACHE_HOME=str(cache),
                PYTHONPATH=str(PAYLOAD/'site'),LD_LIBRARY_PATH=str(PAYLOAD/'python/lib'),
                PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',
                PYTHONPYCACHEPREFIX=str(cache/'unpopulated-pycache'),
                HF_HOME=str(cache/'hf'),TORCH_HOME=str(cache/'torch'),TRITON_CACHE_DIR=str(cache/'triton'),
                TORCH_EXTENSIONS_DIR=str(cache/'extensions'),CUDA_CACHE_PATH=str(cache/'cuda'),MPLCONFIGDIR=str(cache/'mpl'),
                HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                LC_ALL='C.UTF-8',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid)


def validate():
    paths = {k:RUN/p for k,p in dict(summary='summary-A-VQA-STD.json',primary='primary.json',comparison='comparison.json',
            calibrated='calibration/calibrated.json',selection='calibration/validation-selection.json').items()}
    for raw in ('runs/A-VQA-STD/provenance.json','runs/A-VQA-STD-reload/reload.json'):
        require(owned(RUN/raw, stat.S_ISREG).st_size > 0, 'Missing native training/reload evidence: ' + raw)
    obj = {k:read(p) for k,p in paths.items()}; hashes = {k:sha(p) for k,p in paths.items()}
    summary, primary, comparison = (obj[k] for k in ('summary','primary','comparison'))
    src, = summary['runs']; profile = primary['profile']
    require(stepped() and summary['ok'] is True and src['ok'] is True and src['reload_exact'] is True
            and src['frozen_experts_unchanged'] is True and src['profile'] == profile, 'Missing strict reload/training evidence')
    require(all(profile[k] == v for k,v in dict(protocol='vqav2-standard',scope='full',rank=16,alpha=32,
            lr=.0001,seed=66666,mode='expand',memory=False).items()) and len(profile['tasks']) == 10, 'Wrong run profile')
    cal = obj['calibrated']
    require(primary['complete'] is True and comparison['complete'] is True and cal['complete'] is True
            and primary['strict_summary_sha256'] == hashes['summary'] and comparison['primary_sha256'] == hashes['primary']
            and comparison['calibrated_sha256'] == hashes['calibrated'] and cal['validation_selection_sha256'] == hashes['selection']
            and len(cal['stages']) == 10 and len(obj['selection']['grid']) == 85, 'Incomplete or mismatched scientific certificate')
    for k, source in [('primary',primary['hard']),('rank16_calibrated',cal['metrics'])]:
        scores = comparison[k]
        require(all(type(scores[m]) in (float,int) and math.isfinite(scores[m]) and scores[m] == source[m]
                    for m in ('AP','Forget','BWT','acquisition')), 'Missing or non-finite ' + k + ' scores')
    return dict(sha256=hashes, hard=comparison['primary'], calibrated=comparison['rank16_calibrated'])


def recheck_before_training():
    """Called by the admitted science controller after slow CPU-only input hashing."""
    import allocation as guard
    require(os.getuid() == os.geteuid() != 0 and pwd.getpwuid(os.getuid()).pw_name == 'user'
            and socket.gethostname().split('.')[0] == 'user-G5500-V7' and Path.cwd() == WORK/RUN,
            'Training requires the admitted ordinary-user controller')
    row = read(WORK/STATE)
    require(row['campaign'] == CAMPAIGN and row['state'] == 'WORKER_SPAWNED'
            and row['worker'] == token(os.getpid(),guard) and row['supervisor'] == token(os.getppid(),guard)
            and row['uuid'] == os.environ.get('CUDA_VISIBLE_DEVICES'), 'Controller is not the admitted worker')
    selected = next((d for d in guard.inspect()['idle']
                     if (d['uuid'],d['minor']) == (row['uuid'],row['minor'])), None)
    require(selected is not None, 'GPU no longer eligible after input verification; no training started')
    return selected


def tell(fd, row):
    # An operator disconnect must not terminate an admitted run.
    try:
        os.write(fd, (json.dumps(row)+'\n').encode())
    except BrokenPipeError:
        pass
    finally:
        os.close(fd)


def supervise(guard, gpu, seal, ack):
    os.setsid()
    with open(os.devnull,'rb') as null, (RUN/'remote.log').open('xb',buffering=0) as log:
        os.dup2(null.fileno(),0); os.dup2(log.fileno(),1); os.dup2(log.fileno(),2)
        row = dict(campaign=CAMPAIGN, state='ADMITTED', uuid=gpu['uuid'], minor=gpu['minor'], manifest_sha256=seal,
                   supervisor=token(os.getpid(),guard), admitted_ns=time.time_ns(), optimizer_step_confirmed=False)
        try:
            publish(row)
            env = environment(gpu['uuid'])
            cmd = [str(PYTHON),'-B','-s','-X','pycache_prefix='+env['PYTHONPYCACHEPREFIX'],
                   str(BUNDLE/'science.py'),'--bundle',str(BUNDLE),'--run',str(WORK/RUN)]
            row.update(room()); current = guard.inspect()['idle']
            chosen = next((d for d in current if (d['uuid'],d['minor']) == (gpu['uuid'],gpu['minor'])),None)
            require(chosen is not None,'Assigned GPU no longer eligible at spawn; no science started')
            proc = subprocess.Popen(cmd,cwd=WORK/RUN,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            row.update(state='WORKER_SPAWNED',gpu_at_spawn=chosen,pid=proc.pid,spawn_ns=time.time_ns())
            try:
                row['worker'] = token(proc.pid,guard)
            except (FileNotFoundError, ValueError):
                # Very early exit still needs a wait/record, not an invented PID identity.
                pass
            publish(row); tell(ack,row); ack=None
            row['exit_code'] = proc.wait(); require(row['exit_code'] == 0,'Science process exited unsuccessfully')
            row['validation'] = validate(); row['state'] = 'PASSED'
        except Exception as ex:
            row.update(state='FAILED',detail=str(ex)); traceback.print_exc(file=sys.stderr)
        row.update(finished_ns=time.time_ns(),optimizer_step_confirmed=stepped()); publish(row)
        if ack is not None:
            tell(ack,row)


def start(fd, guard, seal):
    if os.path.lexists(RUN):
        return dict(status(guard),start_refused='Already claimed; no retry or overwrite'), 1
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return dict(state='BLOCKED',detail='Another admission owns the lock; use status',optimizer_step_confirmed=False), 1
    if os.path.lexists(RUN):
        return dict(status(guard),start_refused='Already claimed; no retry or overwrite'), 1
    try:
        room(); report = guard.inspect()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return dict(state='BLOCKED',detail=str(error),optimizer_step_confirmed=False), 1
    if not report['idle']:
        if report['allocation_needed_for']:
            report['administrator_handoff'] = 'scripts/sclab3/vqa_rank16/allocation.md'
        return dict(state='BLOCKED',optimizer_step_confirmed=False,**report), 1
    from assets import preclaim
    try:
        # No read of the large feature payload here: fail on missing/unreadable
        # paths or incorrect sizes before consuming the sole training attempt.
        preclaim(BUNDLE)
    except (OSError, ValueError) as error:
        return dict(state='BLOCKED',detail='Asset preclaim: ' + str(error),optimizer_step_confirmed=False), 1
    RUN.mkdir(mode=0o700)
    r,w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            supervise(guard,report['idle'][0],seal,w)
        finally:
            os._exit(0)
    os.close(w)
    with os.fdopen(r) as stream:
        message = stream.readline()
    if not message:
        return dict(state='INTERRUPTED',detail='Admission interrupted before acknowledgment; inspect run/remote.log',optimizer_step_confirmed=stepped()),1
    row = json.loads(message)
    return row, int(row['state'] != 'WORKER_SPAWNED')


def main():
    require(sys.argv[1:] in (['start'],['status']), 'Usage: remote.py {start,status}')
    os.umask(0o077); resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    fd, seal = enter()
    try:
        guard = load_guard()
        return start(fd,guard,seal) if sys.argv[1]=='start' else (status(guard),0)
    finally:
        os.close(fd)


if __name__ == '__main__':
    try:
        result, rc = main()
    except Exception as error:
        result, rc = dict(state='ERROR',detail=str(error)),1
    print(json.dumps(result,sort_keys=True,allow_nan=False), flush=True)
    sys.exit(rc)
