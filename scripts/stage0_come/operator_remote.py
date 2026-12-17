"""Ordinary-user Stage 0-A supervisor, invoked by operator_cli.py. Never changes the input campaign."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time

CAMPAIGN = 'come-stage0-a-seed10-v1'
ADAPTIVE_CAMPAIGN = 'come-stage0-adaptive-seed10-v1'
PARENT = Path('/data/midori')
BASE = PARENT / CAMPAIGN
OLD = PARENT / 'ours-xattn-o-comp-6666-v1'
ASSETS = OLD / 'payload'
PIN = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
GIB = 1 << 30
ARMS = tuple(f'S0-{i}' for i in range(5))
ADAPTIVE_ARMS = ARMS + ('S0-5', 'S0-6', 'S0-7')
# Includes the <32 MiB upload plus filesystem block/directory overhead.
CHECKOUT_BUDGET = 64 << 20


def campaign(adaptive):
    return ADAPTIVE_CAMPAIGN if adaptive else CAMPAIGN


def select_workspace(adaptive):
    # One remote invocation (including each detached supervisor) owns one workspace.
    global BASE
    BASE = PARENT / campaign(adaptive)

UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
# S0-3 retains eight dense fp32 trunk snapshots for S0-4; the sealed
# composition fold allowance covers an expanding bank, not that trajectory.
def remaining_budget(first, fold_budget, adaptive=False):
    arms = ADAPTIVE_ARMS if adaptive else ARMS
    return sum(max(fold_budget, 7 * GIB) if arm in ('S0-3','S0-5','S0-6','S0-7') else fold_budget for arm in arms[first:])

RECEIPTS = ('artifacts/yonsei-dc1/come-router-gate-3075311/nextqa.json',
            'artifacts/yonsei-dc1/scot-remaining/nextqa-readiness-2692481.json',
            'artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/readiness-nextqa.json')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def host():
    need(pwd.getpwuid(os.getuid()).pw_name == 'user' and os.getuid() != 0 and
         socket.gethostname().split('.')[0] == 'user-G5500-V7', 'ordinary SCLAB3 user required')
    mount = subprocess.check_output(['/usr/bin/findmnt', '-rn', '-o', 'TARGET,FSTYPE', '-M', '/data'], text=True).split()
    need(mount == ['/data', 'ext4'] and PARENT.resolve() == PARENT and PARENT.stat().st_uid == os.getuid()
         and PARENT.stat().st_dev == Path('/data').stat().st_dev != Path('/').stat().st_dev, 'unsafe storage mount')


def workspace():
    st = BASE.lstat()
    need(BASE.resolve() == BASE and stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700
         and st.st_uid == os.getuid() and st.st_dev == PARENT.stat().st_dev, 'unexpected campaign directory')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_seal():
    raw = (OLD/'control/manifest.json').read_bytes()
    need(ASSETS.resolve() == ASSETS and hashlib.sha256(raw).hexdigest() == PIN and
         json.loads((OLD/'control/sealed.json').read_bytes())['sha256'] == PIN, 'missing original sealed composition payload')
    manifest = json.loads(raw)
    # Authenticate executable runtime before executing it. Trainer authenticates only its train/val
    # populations and model; admission must not open test data to derive experiment evidence.
    for name, record in manifest['entries'].items():
        if not name.startswith(('python/', 'site/')):
            continue
        path = ASSETS/name
        need(path.resolve(strict=True).is_relative_to(ASSETS), 'external runtime member: '+name)
        if 'link' in record:
            need(os.readlink(path) == record['link'], 'runtime link mismatch: '+name)
        else:
            need(not path.is_symlink() and path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], 'runtime mismatch: '+name)
    return manifest['fold_budget']


def admit(uuid, budget):
    import allocation
    from preflight import check
    need(UUID.fullmatch(uuid), 'explicitly allocated L40S UUID required')
    report = check(receipt=allocation.accepted)
    need(any(row['uuid'] == uuid for row in report.get('idle_l40s', [])),
         'allocated L40S did not pass current checks (unverified display needs a fresh campaign receipt); '+str(report))
    mem = next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    need(mem >= 56*GIB, 'need 48 GiB RAM + 8 GiB headroom')
    need(shutil.disk_usage(PARENT).free >= 17*GIB + budget, 'insufficient /data free space for remaining arms and 17 GiB headroom')
    return report


def save(name, value):
    tmp = BASE/(name+'.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True)+'\n'); tmp.replace(BASE/name)


def arm_commands(repo, runs, assets, adaptive=False):
    python = str(assets/'python/bin/python3.10')
    for arm in (ADAPTIVE_ARMS if adaptive else ARMS):
        cmd = [python, '-B', str(repo/'scripts/stage0_come/train_arm.py'), '--assets', str(assets), '--arm', arm, '--output', str(runs/arm)]
        if arm == 'S0-4':
            cmd += ['--source', str(runs/'S0-3')]
        yield arm, cmd
    yield 'report', [python, '-B', '-m', 'scripts.stage0_come.scoring', *(['--adaptive'] if adaptive else []),
                     '--root', str(runs), '--output', str(runs/'report.json')]


def supervisor(adaptive=False):
    if adaptive: select_workspace(True)
    arms = ADAPTIVE_ARMS if adaptive else ARMS
    workspace(); repo = BASE/'checkout'; runs = BASE/'runs'; cache = BASE/'scratch'
    job = json.loads((BASE/'job.json').read_text()); uuid = job['uuid']; budget = job['arm_budget']
    env = dict(PATH=f'{ASSETS}/python/bin:/usr/bin:/bin', HOME=str(cache), TMPDIR=str(cache), XDG_CACHE_HOME=str(cache),
               NLTK_DATA=str(ASSETS/'resources/nltk'), CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=os.pathsep.join(map(str,(repo, repo/'ours_vlt5/src', ASSETS/'site'))), PYTHONHASHSEED='0', PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               WANDB_MODE='disabled', LC_ALL='C.UTF-8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    # Non-blocking lock on the private directory; overlapping `continue` can never execute an arm twice.
    lock = os.open(BASE, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = json.loads((BASE/'status.json').read_text())
    need(prior['state'] in ('STAGED','BLOCKED'), 'not eligible for dispatch')
    done = prior.get('completed', [])
    need(done == list(arms[:len(done)]), 'invalid completed arm prefix')
    try:
        for i, (arm, cmd) in enumerate(arm_commands(repo,runs,ASSETS,adaptive)):
            if arm in done: continue
            if arm in arms:
                try:
                    report = admit(uuid, remaining_budget(i, budget, adaptive))
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    save('status.json', dict(state='BLOCKED', current=arm, completed=done, error=str(exc)))
                    return
                save('admission-'+arm+'.json', report)
            save('status.json', dict(state='RUNNING', current=arm, completed=done, pid=os.getpid()))
            with (BASE/(arm+'.log')).open('xb') as log:
                subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            done.append(arm)
        need(isinstance(json.loads((runs/'report.json').read_text()), dict), 'missing scoring report')
        save('status.json', dict(state='COMPLETE', completed=done))
    except BaseException as exc:
        save('status.json', dict(state='FAILED', completed=done, error=str(exc))); raise
    finally:
        os.close(lock)


def collect(stream):
    need(json.loads((BASE/'status.json').read_text())['state'] in ('COMPLETE', 'FAILED'), 'cannot fetch changing outputs')
    # Never follow links to old payloads. Exclude scratch and private copies of native resources.
    with tarfile.open(fileobj=stream, mode='w|gz', compresslevel=1) as tar:
        for parent, dirs, files in os.walk(BASE):
            dirs[:] = sorted(d for d in dirs if d not in ('scratch','native','__pycache__') and not (Path(parent)/d).is_symlink())
            for file in sorted(files):
                p = Path(parent)/file
                if stat.S_ISREG(p.lstat().st_mode):
                    tar.add(p, str(p.relative_to(BASE)), recursive=False)


def spawn(adaptive=False):
    here = BASE/'checkout/scripts/stage0_come'
    with (BASE/'supervisor.log').open('ab') as log:
        # Existing legacy checkouts expose only supervisor() without arguments.
        invocation = 'supervisor(True)' if adaptive else 'supervisor()'
        subprocess.Popen(['/usr/bin/python3','-IB','-c',f'import sys;sys.path.insert(0,{str(here)!r});from operator_remote import supervisor;{invocation}'], cwd=BASE,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print('Supervisor spawned; use status for progress. Training is not yet confirmed.')


def remote(action, uuid='', digest='', adaptive=False):
    select_workspace(adaptive)
    os.umask(0o077); os.environ.update(PATH='/usr/bin:/bin', LC_ALL='C'); host()
    if action == 'launch':
        need(not os.path.lexists(BASE), 'existing campaign; use status/fetch. Never restart or overwrite it.')
        blob = sys.stdin.buffer.read(32 << 20)
        need(hashlib.sha256(blob).hexdigest() == digest, 'truncated or changed code transfer')
        sources = json.loads(blob); budget = verify_seal()
        admission = admit(uuid, remaining_budget(0, budget, adaptive) + (CHECKOUT_BUDGET if adaptive else 0))
        BASE.mkdir(mode=0o700); workspace(); repo = BASE/'checkout'; repo.mkdir()
        for name, text in sources.items():
            n = Path(name)
            need(n.parts and not n.is_absolute() and '..' not in n.parts and str(n) == name, 'invalid package member')
            p = repo/n; p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('x') as f: f.write(text)
            p.chmod(0o400)
        for sub in ('runs','scratch'): (BASE/sub).mkdir()
        save('job.json', dict(uuid=uuid, payload_sha256=PIN, checkout_sha256=digest, arm_budget=budget, staged_ns=time.time_ns()))
        save('admission.json', admission); save('status.json',dict(state='STAGED'))
        spawn(adaptive)
    elif not os.path.lexists(BASE):
        need(action=='status','campaign not staged'); print('NOT_STAGED')
    else:
        workspace()
        if action=='status': print((BASE/'status.json').read_text(), end='')
        elif action=='continue':
            need(json.loads((BASE/'status.json').read_text())['state']=='BLOCKED', 'only admission-blocked arms may continue')
            spawn(adaptive)
        elif action=='fetch': collect(sys.stdout.buffer)
        else: raise ValueError('unknown action')
