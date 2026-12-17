#!/usr/bin/python3 -I
"""Root-owned control plane. No privileged reads/writes under any job-writable path."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import stat
import subprocess as sp
import sys
import tempfile
import xml.etree.ElementTree as ET

P = Path
CONTROL = P('/var/lib/scot-native-control')
ROOT = CONTROL / 'private/root'
BIND = P('/run/scot-native-storage')
ANCHOR = P('/var/lib/scot-native-storage/anchor.json')
BUNDLE = BIND / 'scot-native-service'
OUTPUT = BIND / 'scot-native-outputs'
HOME = P('/home/user')
OLD_SITE = HOME / 'midori/vqa-paper-baselines/.venv-scot/lib/python3.10/site-packages'
GATE = P('/usr/local/sbin/scot-runner-gate')
RULE = P('/etc/sudoers.d/scot-native-folds')
FOLDS = tuple('G' + str(i) for i in range(5))
COMMANDS = ('status', 'logs', *('logs ' + f for f in FOLDS), *('start-fold ' + f for f in FOLDS))
LOGIN = 'scot-runner'
GIB = 1024 ** 3
IMAGE_BYTES = 22 * GIB
HEADROOM = 12 * GIB
RAM = 48 * GIB
SAFE_ENV = {'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C', 'SYSTEMD_PAGER': 'cat', 'SYSTEMD_COLORS': '0'}
OLD_GATE = '''#!/bin/dash
if [ "$#" = 2 ] && [ "$1" = -c ] && [ "$2" = scot-status-gate ] &&
   [ "${SSH_ORIGINAL_COMMAND-}" = status ]; then
    printf '%s\\n' 'SCOT_STATUS_OK: training disabled'
    exit 0
fi
printf '%s\\n' 'DENIED: only status is enabled' >&2
exit 1
'''


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def text(*argv, timeout=30):
    return sp.check_output(argv, env=SAFE_ENV, stdin=sp.DEVNULL, text=True, timeout=timeout).strip()


def run(*argv, timeout=300):
    sp.run(argv, env=SAFE_ENV, stdin=sp.DEVNULL, check=True, timeout=timeout)


def mkdir(path, mode):
    path.mkdir()
    path.chmod(mode)


def create(path, data, mode):
    with path.open('xb') as out:
        out.write(data)
    path.chmod(mode)


def trusted(path, owners):
    for p in (*reversed(path.parents), path):
        info = p.lstat()
        need(not stat.S_ISLNK(info.st_mode) and not info.st_mode & 0o022 and info.st_uid in owners,
             'unsafe path owner/mode/link: ' + str(p))


def check_disk():
    admin = pwd.getpwnam('user')
    trusted(ANCHOR, {0})
    record = ANCHOR.lstat()
    need(stat.S_ISREG(record.st_mode) and record.st_gid == 0 and stat.S_IMODE(record.st_mode) == 0o644,
         'expected root-owned storage identity: ' + str(ANCHOR))
    identity = json.loads(ANCHOR.read_text())
    trusted(BIND.parent, {0})
    for mount in (P('/data'), BIND):
        need(text('findmnt', '-rn', '-o', 'TARGET,FSTYPE', '-M', mount).split() == [str(mount), 'ext4'],
             'expected exact ext4 mount: ' + str(mount))
    device = P('/dev/sdb1').lstat()
    storage = BIND.lstat()
    need(stat.S_ISBLK(device.st_mode) and P('/data').stat().st_dev == storage.st_dev == device.st_rdev
         and stat.S_ISDIR(storage.st_mode) and stat.S_IMODE(storage.st_mode) == 0o700
         and (storage.st_uid, storage.st_gid) == (admin.pw_uid, admin.pw_gid)
         and all(type(identity.get(k)) is int and identity[k] == v for k, v in
                 zip(('dev', 'ino', 'uid', 'gid'), (storage.st_dev, storage.st_ino, storage.st_uid, storage.st_gid))),
         'private storage does not match root-recorded ext4 directory')


def home_source(path, admin):
    # Reject even transient aliases: do not realpath through a writable ancestor
    # then decide to trust only the final, possibly safe-looking spelling.
    data_dev = BIND.stat().st_dev
    for component in (*reversed(path.parents), path):
        st = component.lstat()
        need(st.st_dev != data_dev and not stat.S_ISLNK(st.st_mode) and st.st_uid in (0, admin.pw_uid)
             and not st.st_mode & 0o022, 'unsafe executable source (link, /data, owner or write access): ' + str(component))


def inspect_tree(tree, admin, host_source):
    dev = tree.lstat().st_dev
    pending = [tree]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                st = entry.stat(follow_symlinks=False)
                need(st.st_dev == dev and st.st_uid in (0, admin.pw_uid), 'foreign device or owner: ' + entry.path)
                if stat.S_ISLNK(st.st_mode):
                    if host_source:
                        # Only initial '..' segments may go upwards, and only
                        # within this tree. A chain of such links cannot escape.
                        target = P(os.readlink(entry.path))
                        parts = list(target.parts)
                        while parts and parts[0] == '..':
                            parts.pop(0)
                        need(not target.is_absolute() and '..' not in parts and
                             P(os.path.normpath(P(entry.path).parent / target)).is_relative_to(tree),
                             'external source symlink: ' + entry.path)
                    continue  # job-only bundle links resolve inside the isolated job root
                need(not st.st_mode & 0o022, 'group/world-writable mounted file: ' + entry.path)
                if stat.S_ISDIR(st.st_mode):
                    pending.append(entry.path)
                else:
                    need(stat.S_ISREG(st.st_mode), 'special file in mounted tree: ' + entry.path)


def installed_site(admin):
    home_source(OLD_SITE, admin)
    inspect_tree(OLD_SITE, admin, True)
    # Added by a plain path line, never as a site directory: inherited .pth
    # files are not processed. Don't permit interpreter startup hooks either.
    need(not any(p.name.split('.')[0] in ('usercustomize', 'sitecustomize') for p in OLD_SITE.iterdir()),
         'custom site startup hook in existing environment')


def installer(action):
    admin = pwd.getpwnam('user')
    need(os.geteuid() == admin.pw_uid != 0, 'installer only: expected unprivileged administrator')
    check_disk()
    if action == 'check-storage':
        return
    try:
        installed_site(admin)
    except (RuntimeError, OSError) as exc:
        print('Not executing the historical environment; installing private pinned wheels:', exc, file=sys.stderr)
        site = 'private'
    else:
        site = OLD_SITE
    print(site)


def physical_paths():
    admin = pwd.getpwnam('user')
    owners = {0, admin.pw_uid}
    trusted(BUNDLE / 'worker.sh', owners)
    need(text('findmnt', '-rn', '-o', 'TARGET', '-T', BUNDLE) == str(BIND), 'bundle outside pinned mount')
    runtime = BUNDLE / 'runtime'
    python = runtime / 'bin/python3.10'
    trusted(python, owners)
    need(python.is_file() and os.access(python, os.X_OK), 'missing private CPython executable')
    inspect_tree(runtime, admin, True)
    point = BUNDLE / 'base-packages'
    record = BUNDLE / 'base-packages-path'
    trusted(point, owners)
    trusted(record, owners)
    value = record.read_text().rstrip('\n')
    mounts = {}
    if value == str(point):
        trusted(point / 'torch/__init__.py', owners)
        need((point / 'torch/__init__.py').is_file(), 'missing private base packages')
    else:
        need(value == str(OLD_SITE) and point.is_dir() and not any(point.iterdir()),
             'invalid external base packages or nonempty bind destination')
        installed_site(admin)
        mounts['base-packages'] = OLD_SITE
    inspect_tree(BUNDLE, admin, False)
    return mounts


def _verified_display_exe(proc_exe):
    shell = '/usr/bin/gnome-shell'
    current = os.stat(shell)
    with open(proc_exe, 'rb') as binary:
        st = os.fstat(binary.fileno())
        if os.path.samestat(st, current):
            return True
        # Jammy amd64 42.9-0ubuntu2.3: verify the opened, unlinked inode,
        # not the process's display name or the post-upgrade pathname.
        return (st.st_dev == current.st_dev and st.st_nlink == 0 and st.st_uid == 0
                and stat.S_ISREG(st.st_mode) and not st.st_mode & 0o022 and st.st_size == 27264
                and os.readlink(f'/proc/self/fd/{binary.fileno()}') == shell + ' (deleted)'
                and hashlib.sha256(binary.read(27265)).hexdigest()
                == 'eb386ccf4cf786e8400e0f769abd7882143a39b0bd1919b35d67756aa30a5d3d')


def idle_processes(procs):
    if procs is None or (procs.text or '').strip():
        return False
    for item in procs:
        # The verified SCLAB3 idle baseline includes a tiny GNOME display context.
        # A matching display name alone is not identity. Never ignore C or C+G.
        pid = item.findtext('pid', '')
        mem = re.fullmatch(r'(\d+) MiB', item.findtext('used_memory', ''))
        if (item.tag != 'process_info' or item.findtext('type') != 'G' or item.findtext('process_name') != '/usr/bin/gnome-shell'
                or not re.fullmatch(r'[1-9][0-9]*', pid) or not mem or int(mem[1]) > 16):
            return False
        try:
            if not _verified_display_exe('/proc/' + pid + '/exe'):
                return False
        except OSError:
            return False
    return True


def gpus():
    # XML includes physical minor_number plus compute AND graphics process records.
    xml = ET.fromstring(text('nvidia-smi', '-q', '-x', timeout=25))
    idle = []
    for gpu in xml.findall('gpu'):
        if gpu.findtext('product_name') not in ('L40S', 'NVIDIA L40S'):
            continue
        minor_s, uuid = gpu.findtext('minor_number', ''), gpu.findtext('uuid', '')
        need(re.fullmatch(r'0|[1-9][0-9]{0,2}', minor_s) and re.fullmatch(r'GPU-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}', uuid), 'missing GPU UUID/minor mapping')
        minor = int(minor_s)
        node = P('/dev/nvidia' + minor_s).lstat()
        ctl = P('/dev/nvidiactl').lstat()
        need(stat.S_ISCHR(node.st_mode) and stat.S_ISCHR(ctl.st_mode) and os.minor(node.st_rdev) == minor and os.major(node.st_rdev) == os.major(ctl.st_rdev), 'inconsistent NVIDIA device mapping')
        procs = gpu.find('processes')
        used = re.fullmatch(r'(\d+) MiB', gpu.findtext('fb_memory_usage/used', ''))
        if (idle_processes(procs) and used and int(used[1]) <= 64
                and gpu.findtext('utilization/gpu_util') == '0 %'):
            idle.append((minor, uuid))
    return sorted(idle)


def unit(fold):
    return 'scot-nextqa-' + fold + '.service'


def properties(fold):
    result = sp.run(['systemctl', 'show', '-p', 'LoadState,ActiveState,SubState,Result,ExecMainStatus,MemoryCurrent', unit(fold)], env=SAFE_ENV, capture_output=True, text=True, timeout=15)
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    need(result.returncode in (0, 4) and 'LoadState' in fields and 'SubState' in fields, 'cannot inspect ' + unit(fold))
    return fields


def live_jobs():
    live = {}
    for fold in FOLDS:
        fields = properties(fold)
        if fields['LoadState'] == 'not-found' or fields['ActiveState'] in ('inactive', 'failed') or fields['SubState'] == 'exited':
            continue
        live[fold] = fields
    return live


def choose_gpu(live):
    reserved = {(CONTROL / ('reserved-' + fold)).read_text().strip() for fold in live}
    choices = [gpu for gpu in gpus() if gpu[1] not in reserved]
    need(choices, 'no idle, unreserved L40S (0% utilization, <=64 MiB, only verified tiny GNOME graphics contexts permitted)')
    return choices[0]


def memory_room(live):
    available = re.search(r'^MemAvailable:\s+(\d+) kB$', P('/proc/meminfo').read_text(), re.M)
    need(available is not None, 'unknown host RAM headroom')
    unspent = sum(max(0, RAM - (int(size) if size.isdecimal() else 0)) for size in (p['MemoryCurrent'] for p in live.values()))
    need(int(available[1]) * 1024 >= unspent + RAM + HEADROOM, 'insufficient host RAM headroom for another 48 GiB cap')
    need(len(os.sched_getaffinity(0)) >= 4 * (1 + len(live)) + 2, 'insufficient host CPU headroom')


def work_tree(mountpoint):
    # Only called immediately after mounting a freshly created, empty filesystem.
    gid = pwd.getpwnam(LOGIN).pw_gid
    for name in ('work', 'tmp'):
        child = mountpoint / name
        child.mkdir()
        os.chown(child, 0, gid)
        child.chmod(0o2770)


def check_output():
    st = OUTPUT.lstat()
    need(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == 0
         and st.st_dev == BIND.stat().st_dev and text('findmnt', '-rn', '-o', 'TARGET', '-T', OUTPUT) == str(BIND),
         'expected private root-owned outputs directly on pinned mount')


def reserve_volume(fold):
    check_disk()
    check_output()
    need(shutil.disk_usage(OUTPUT).free >= IMAGE_BYTES + HEADROOM, 'need 22 GiB for a hard-capped fold image plus 12 GiB free on /data')
    directory = OUTPUT / fold
    mkdir(directory, 0o700)  # persistent duplicate fence, including partial provisioning
    image = directory / 'work.ext4'
    with image.open('xb') as stream:
        os.posix_fallocate(stream.fileno(), 0, IMAGE_BYTES)
    run('mkfs.ext4', '-q', '-F', '-m', '0', '-E', 'nodiscard,lazy_itable_init=0,lazy_journal_init=0', image)
    with image.open('r+b') as stream:
        os.posix_fallocate(stream.fileno(), 0, IMAGE_BYTES)  # account for any holes introduced by mkfs
    need(image.stat().st_blocks * 512 >= IMAGE_BYTES and shutil.disk_usage(OUTPUT).free >= HEADROOM, 'image not physically reserved or headroom lost')
    mountpoint = directory / 'volume'
    mkdir(mountpoint, 0o700)
    run('mount', '-t', 'ext4', '-o', 'loop,nodev,nosuid,noexec,nodiscard', image, mountpoint)
    work_tree(mountpoint)
    return mountpoint


def launch(fold, gpu, mountpoint, mounts):
    minor, uuid = gpu
    probe = fold == 'probe'
    args = ['systemd-run', '--unit=' + unit(fold), '--service-type=exec']
    if probe:
        args += ['--wait', '--collect']
    # A different identity per fold also hides sibling jobs under ProtectProc=invisible.
    props = [f'RootDirectory={ROOT}', 'WorkingDirectory=/work', 'DynamicUser=yes', 'User=scot-job-' + fold.lower(),
             'Group=scot-runner', 'MountAPIVFS=yes', 'PrivateDevices=yes', 'DevicePolicy=closed', 'PrivateNetwork=yes', 'PrivateIPC=yes',
             'PrivateMounts=yes', 'ProtectProc=invisible', 'ProtectSystem=strict', 'ProtectHome=yes', 'ProtectKernelTunables=yes',
             'ProtectKernelLogs=yes', 'ProtectKernelModules=yes', 'ProtectControlGroups=yes', 'ProtectClock=yes', 'ProtectHostname=yes',
             'NoNewPrivileges=yes', 'CapabilityBoundingSet=', 'AmbientCapabilities=', 'RestrictNamespaces=yes', 'RestrictSUIDSGID=yes',
             'RestrictRealtime=yes', 'LockPersonality=yes', 'SystemCallArchitectures=native', 'RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK',
             'InaccessiblePaths=-+/dev/pts -+/dev/ptmx -+/dev/mqueue -+/dev/hugepages -+/sys/fs/cgroup -+/proc/driver/nvidia/clients -+/run/host',
             'TemporaryFileSystem=/dev/shm:rw,nosuid,nodev,noexec,size=2G,mode=1777', 'MemoryMax=' + ('8G' if probe else '48G'), 'MemorySwapMax=0', 'TasksMax=256',
             'CPUQuota=400%', 'IOWeight=50', 'UMask=0077', 'LimitCORE=0', 'RuntimeMaxSec=' + ('600' if probe else '172800'),
             'TimeoutStopSec=30', 'KillMode=control-group', 'StandardInput=null', 'StandardOutput=journal', 'StandardError=journal',
             'LogRateLimitIntervalSec=30s', 'LogRateLimitBurst=120', 'RemainAfterExit=' + ('no' if probe else 'yes')]
    for src in ('/usr/bin', '/usr/lib', '/bin', '/lib', '/lib64'):
        props.append(f'BindReadOnlyPaths={P(src).resolve(strict=True)}:{src}:norbind')
    props.append(f'BindReadOnlyPaths={BUNDLE}:/opt/scot:norbind')
    for name, src in mounts.items():
        props.append(f'BindReadOnlyPaths={src}:/opt/scot/{name}:norbind')
    for name, dst in [('work', '/work'), ('tmp', '/tmp'), ('tmp', '/var/tmp')]:
        props.append(f'BindPaths={mountpoint}/{name}:{dst}:norbind')
    for node in ('/dev/nvidiactl', '/dev/nvidia-uvm', '/dev/nvidia' + str(minor)):
        need(stat.S_ISCHR(os.lstat(node).st_mode), 'missing NVIDIA char node: ' + node)
        props += [f'BindPaths={node}:{node}:norbind', f'DeviceAllow={node} rw']
    for prop in props:
        args += ['--property=' + prop]
    env = {'SCOT_GPU_MINOR': str(minor), 'CUDA_VISIBLE_DEVICES': uuid, 'SCOT_LOGIN_GID': str(pwd.getpwnam(LOGIN).pw_gid),
           'SCOT_HOST_NET': str(os.stat('/proc/self/ns/net').st_ino), 'SCOT_HOST_IPC': str(os.stat('/proc/self/ns/ipc').st_ino),
           'SCOT_HOST_SHM_DEV': str(os.stat('/dev/shm').st_dev), 'HOME': '/work', 'TMPDIR': '/tmp', 'PATH': '/opt/scot/env/bin:/usr/bin:/bin',
           'NCCL_SOCKET_IFNAME': 'lo', 'GLOO_SOCKET_IFNAME': 'lo', 'PYTHONDONTWRITEBYTECODE': '1', 'LANG': 'C.UTF-8'}
    args += ['--setenv=' + k + '=' + v for k, v in env.items()]
    run(*args, '--', '/bin/dash', '/entry', fold, timeout=650 if probe else 60)


def probe(gpu, mounts):
    # Lifetime is one probe; do not reuse worker-writable files, even across probes.
    path = P(tempfile.mkdtemp(prefix='scot-native-probe-', dir='/run'))
    run('mount', '-t', 'tmpfs', '-o', 'size=1G,mode=0700,nosuid,nodev,noexec', 'scot-probe', path)
    try:
        work_tree(path)
        launch('probe', gpu, path, mounts)
    except sp.SubprocessError:
        print('Read-only interpreter and package sources:', *(str(p) for p in mounts.values()), file=sys.stderr)
        logs(['probe'])
        raise
    finally:
        # Never recurse into job files (including on unmount failure).
        run('umount', path)
        path.rmdir()


def make_root():
    mkdir(ROOT.parent, 0o700)
    mkdir(ROOT, 0o755)
    for name in ('usr', 'usr/bin', 'usr/lib', 'bin', 'lib', 'lib64', 'etc', 'opt', 'opt/scot', 'proc', 'sys', 'dev', 'run', 'var', 'var/tmp', 'tmp', 'work'):
        mkdir(ROOT / name, 0o755)
    (ROOT / 'usr/lib64').symlink_to('/lib64')
    create(ROOT / 'etc/hosts', ('127.0.0.1 localhost ' + os.uname().nodename + '\n::1 localhost\n').encode(), 0o644)
    create(ROOT / 'etc/nsswitch.conf', b'hosts: files\npasswd: files\ngroup: files\n', 0o644)
    create(ROOT / 'etc/ld.so.cache', P('/etc/ld.so.cache').read_bytes(), 0o644)
    create(ROOT / 'check-isolation.py', (CONTROL / 'check-isolation.py').read_bytes(), 0o644)
    create(ROOT / 'entry', b'set -eu\n/usr/bin/python3 -I /check-isolation.py\nexec /bin/bash /opt/scot/worker.sh "$1"\n', 0o644)
    # This inode permits a real, nondestructive negative kernel device-filter check.
    dev = os.stat('/dev/nvidiactl').st_rdev
    need(not P('/dev/nvidia230').exists(), 'sentinel minor collision')
    sentinel = ROOT / 'denied-gpu-device'
    os.mknod(sentinel, stat.S_IFCHR | 0o666, os.makedev(os.major(dev), 230))
    sentinel.chmod(0o666)


def require_no_runner_sudo():
    result = sp.run(['/usr/bin/sudo', '-n', '-ll', '-U', LOGIN], env=SAFE_ENV, stdin=sp.DEVNULL,
                    stdout=sp.PIPE, stderr=sp.STDOUT, text=True, timeout=30)
    denial = f'User {LOGIN} is not allowed to run sudo on {os.uname().nodename}.'
    # sudo can successfully list a policy with no grants. Errors, empty
    # listings and denials mixed with any other output are not proof.
    need(result.returncode in (0, 1) and result.stdout.splitlines() == [denial],
         f'no-sudo policy not established for {LOGIN} (rc={result.returncode}): {result.stdout.strip()}')


def activate():
    runner = pwd.getpwnam(LOGIN)
    need(runner.pw_shell == str(GATE) and runner.pw_dir == '/var/lib/scot-runner' and runner.pw_uid != 0 and runner.pw_gid != 0,
         'unexpected restricted login account')
    need(set(os.getgrouplist(LOGIN, runner.pw_gid)) == {runner.pw_gid}, 'runner has supplementary groups')
    trusted(GATE, {0})
    keys = P(runner.pw_dir) / '.ssh/authorized_keys'
    trusted(keys, {0})
    need(re.fullmatch(r'restrict,command="scot-status-gate" ssh-ed25519 [A-Za-z0-9+/=]+(?: [^\r\n]*)?\n?', keys.read_text()), 'expected a single unchanged restricted key')
    allowed = ', '.join(str(CONTROL / 'control.py') + ' ' + cmd for cmd in COMMANDS)
    rules = f'{LOGIN} ALL=(root) NOPASSWD: NOSETENV: {allowed}\n'
    if (CONTROL / 'enabled').is_file() and GATE.read_bytes() == (CONTROL / 'login-gate.sh').read_bytes():
        check_output()
        trusted(RULE, {0})
        need(RULE.read_text() == rules, 'existing sudoers differs')
        print('RESTRICTED_GATE_ALREADY_ENABLED; no changes or training submission.')
        return
    need(GATE.read_text() == OLD_GATE, 'original status-only gate differs; not replacing it')
    require_no_runner_sudo()
    need(not os.path.lexists(RULE) and not os.path.lexists(OUTPUT), 'existing activation policy or outputs; nothing overwritten')
    trusted(RULE.parent, {0})
    need(text('stat', '-fc', '%T', '/sys/fs/cgroup') == 'cgroup2fs' and P('/proc/1/comm').read_text().strip() == 'systemd', 'need systemd and unified cgroup2')
    mounts = physical_paths()
    for f in (*FOLDS, 'probe'):
        need(properties(f)['LoadState'] == 'not-found', 'preexisting service name: ' + unit(f))
        try:
            pwd.getpwnam('scot-job-' + f.lower())
        except KeyError:
            pass
        else:
            raise RuntimeError('service identity already exists: ' + f)
    gpu = choose_gpu({})
    if not (CONTROL / 'root-prepared').exists():
        make_root()
        create(CONTROL / 'root-prepared', b'custom root ready\n', 0o600)
    probe(gpu, mounts)
    mkdir(OUTPUT, 0o700)
    # The helper and every ancestor are immutable to the operator. Do not grant a shell,
    # generic systemd-run, journalctl, group membership, wildcards or SETENV.
    CONTROL.chmod(0o711)
    (CONTROL / 'control.py').chmod(0o755)
    stage = RULE.with_name('.scot-native-folds.new')
    create(stage, rules.encode(), 0o440)
    run('visudo', '-cf', stage)
    new_gate = GATE.with_name('.scot-runner-gate.new')
    create(new_gate, (CONTROL / 'login-gate.sh').read_bytes(), 0o755)
    create(CONTROL / 'enabled', b'positive GPU and negative isolation checks passed\n', 0o600)
    os.link(stage, RULE)  # no overwrite; dot-prefixed staging name is ignored by sudoers
    os.replace(new_gate, GATE)  # atomic cutover from the verified status-only gate
    print('RESTRICTED_GATE_ENABLED: sandbox GPU and isolation probes passed; training was not started.')


def start(fold):
    check_output()
    need(not os.path.lexists(OUTPUT / fold) and properties(fold)['LoadState'] == 'not-found', 'fold already admitted or retained; no duplicate or overwrite')
    mounts = physical_paths()
    live = live_jobs()
    memory_room(live)
    gpu = choose_gpu(live)
    need(shutil.disk_usage(OUTPUT).free >= IMAGE_BYTES + HEADROOM, 'need 22 GiB plus 12 GiB headroom before probing')
    probe(gpu, mounts)
    need(gpu in gpus(), 'GPU became busy; refusing admission')
    volume = reserve_volume(fold)
    memory_room(live_jobs())
    need(gpu in gpus(), 'GPU became busy while reserving disk; image retained, not started')
    create(CONTROL / ('reserved-' + fold), (gpu[1] + '\n').encode(), 0o600)
    launch(fold, gpu, volume, mounts)
    print('ACCEPTED', fold, 'GPU', gpu[1], 'see status/logs for actual training outcome')


def status():
    check_output()
    for fold in FOLDS:
        fields = properties(fold)
        if fields['LoadState'] != 'not-found':
            print(fold, fields['ActiveState'] + '/' + fields['SubState'], 'result=' + fields['Result'], 'exit=' + fields['ExecMainStatus'])
        else:
            print(fold, 'retained; unit not loaded (inspect journal)' if (OUTPUT / fold).exists() else 'not started')
    print('/data available: %.1f GiB; new fold requires 22 GiB + 12 GiB headroom' % (shutil.disk_usage(OUTPUT).free / GIB))


def logs(folds):
    for fold in folds:
        print('===', fold, 'last 40 journal lines, max 32 KiB ===')
        with sp.Popen(['journalctl', '--no-pager', '--quiet', '-n', '40', '-o', 'short-iso', '-u', unit(fold)], env=SAFE_ENV, stdin=sp.DEVNULL, stdout=sp.PIPE) as child:
            data = child.stdout.read(32769)
            if len(data) > 32768:
                child.terminate()
            elif child.wait(timeout=15) != 0:
                raise RuntimeError('journal query failed: ' + fold)
        print(''.join(c for c in data[:32768].decode('utf-8', 'replace') if c in '\n\t' or c.isprintable()).rstrip())


def main():
    os.chdir('/')
    os.umask(0o077)
    need(len(sys.argv) == 2, 'expected one command')
    cmd = sys.argv[1]
    os.environ.clear()
    os.environ.update(SAFE_ENV)
    if cmd in ('check-storage', 'select-base'):
        installer(cmd)
        return
    need(os.geteuid() == 0, 'root helper: invalid invocation')
    check_disk()
    if cmd == 'activate':
        with (CONTROL / 'activate.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            activate()
        return
    need(cmd in COMMANDS and (CONTROL / 'enabled').is_file(), 'not enabled or command denied')
    if cmd == 'status':
        status()
    elif cmd.startswith('logs'):
        logs(FOLDS if cmd == 'logs' else [cmd[-2:]])
    else:
        with (CONTROL / 'admission.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('another admission is in progress; retry after status') from exc
            start(cmd[-2:])


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, sp.SubprocessError, ValueError, ET.ParseError) as exc:
        sys.exit('SCOT_REFUSED: ' + str(exc))
