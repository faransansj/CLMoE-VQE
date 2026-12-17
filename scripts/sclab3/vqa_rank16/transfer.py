"""Standard-library staging for one fixed ordinary-user SCLAB3 run. No scheduler or credentials."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile

CAMPAIGN = 'ours-vqa-rank16-66666-v1'
WORK = Path('/data/midori') / CAMPAIGN
BLOCK = 1 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def member_name(name):
    p = PurePosixPath(name)
    require(name and str(p) == name and not p.is_absolute() and '..' not in p.parts
            and p.parts and not any(c in name for c in '\n\r\x00\\'), f'invalid member {name!r}')
    return name


def regulars(root):
    # No implicit traversal through datasets, environments or prior campaign directories.
    for p in sorted(root.rglob('*')):
        mode = p.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        require(stat.S_ISREG(mode), 'unexpected non-regular member: ' + str(p))
        yield member_name(p.relative_to(root).as_posix()), p


def verify(bundle, header):
    manifest = bundle / 'SHA256SUMS'
    require(not bundle.is_symlink() and bundle.is_dir() and manifest.is_file() and not manifest.is_symlink()
            and file_sha(manifest) == header['manifest_sha256'], 'bundle manifest mismatch')
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split('  ', 1)
        require(re.fullmatch('[0-9a-f]{64}', digest) and name not in expected and name != 'SHA256SUMS',
                'invalid manifest entry')
        expected[member_name(name)] = digest
    require('remote.py' in expected and 'assets.py' in expected and 'science.py' in expected, 'incomplete launch bundle')
    actual = {n: file_sha(p) for n, p in regulars(bundle) if n != 'SHA256SUMS'}
    require(actual == expected, 'bundle contents differ from sealed manifest')


def safe_unpack(archive, target, header):
    require(archive.stat().st_size == header['size_bytes'] and file_sha(archive) == header['archive_sha256'],
            'package transport size or SHA-256 mismatch')
    total = count = 0
    with tarfile.open(archive, 'r|gz') as tf:
        for item in tf:
            name = member_name(item.name)
            require(item.isreg() and not item.issparse(), 'non-regular archive entry: ' + name)
            total += item.size
            count += 1
            require(total <= header['unpacked_bytes'] and count <= header['members'], 'package size exceeds seal')
            p = target / name
            p.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(item) as src, p.open('xb') as dst:
                shutil.copyfileobj(src, dst, BLOCK)
    require(total == header['unpacked_bytes'] and count == header['members'], 'truncated archive')
    verify(target, header)


def check_host():
    require(socket.gethostname().split('.')[0] == 'user-G5500-V7' and os.getuid() != 0
            and pwd.getpwuid(os.getuid()).pw_name == 'user', 'expected ordinary SCLAB3 user')
    parent = WORK.parent
    mount = subprocess.check_output(['findmnt', '-rn', '-o', 'TARGET,FSTYPE', '-M', '/data'], text=True).split()
    st = parent.lstat()
    require(mount == ['/data', 'ext4'] and parent.resolve(strict=True) == parent and stat.S_ISDIR(st.st_mode)
            and st.st_uid == os.getuid() and st.st_dev == Path('/data').stat().st_dev != Path('/').stat().st_dev
            and os.access(parent, os.W_OK | os.X_OK), 'expected writable user-owned /data/midori on separate ext4')


def put_json(path, data):
    # Atomic, exclusive publication. Crashes never leave a half-written claim/seal.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.record-', mode='w') as tmp:
        json.dump(data, tmp, sort_keys=True)
        tmp.write('\n')
        tmp.flush()
        os.link(tmp.name, path)


def check_work():
    st = WORK.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700
            and st.st_dev == WORK.parent.stat().st_dev and os.path.samestat(st, Path.cwd().stat()),
            'workspace path or ownership changed')


def enter(action, header):
    check_host()
    os.umask(0o077)
    # The named workspace is never adopted without our own campaign+content marker.
    try:
        os.chdir(WORK)
    except FileNotFoundError:
        if action != 'start':
            require(action == 'status', 'no staged campaign')
            print(json.dumps({'state': 'NOT_STAGED', 'training_started': False}))
            return False
        WORK.mkdir(mode=0o700)
        os.chdir(WORK)
        check_work()
        put_json(Path('stage.json'), header)
    check_work()
    marker = Path('stage.json')
    require(marker.is_file() and not marker.is_symlink() and json.loads(marker.read_text()) == header,
            'different or unmarked workspace; refusing to overwrite or adopt')
    return True


def stage(header):
    if Path('sealed.json').is_file():
        require(json.loads(Path('sealed.json').read_text()) == header, 'different prior package seal')
        print('REUSE_PACKAGE', flush=True)
        verify(Path('bundle'), header)
        return
    with contextlib.ExitStack() as stack:
        fd = os.open('.', os.O_DIRECTORY | os.O_RDONLY)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = Path('bundle')
        if not os.path.lexists(bundle):
            require(shutil.disk_usage('.').free >= header['size_bytes'] + header['unpacked_bytes'] + (17 << 30),
                    'insufficient /data space for package plus 17 GiB headroom')
            print('SEND_PACKAGE', flush=True)
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir='.', prefix='.staging-')))
            archive = tmp / 'transfer.tar.gz'
            remaining = header['size_bytes']
            with archive.open('xb') as dst:
                while remaining:
                    chunk = sys.stdin.buffer.read(min(remaining, BLOCK))
                    require(chunk, 'interrupted transfer; rerun start after the prior invocation exits')
                    dst.write(chunk)
                    remaining -= len(chunk)
            incoming = tmp / 'bundle'
            incoming.mkdir()
            safe_unpack(archive, incoming, header)
            check_work()
            incoming.rename(bundle)
        else:
            print('REUSE_PACKAGE', flush=True)
            verify(bundle, header)
        if not Path('sealed.json').exists():
            put_json(Path('sealed.json'), header)
        require(json.loads(Path('sealed.json').read_text()) == header, 'different prior package seal')


def main(action, header):
    os.environ.update(PATH='/usr/bin:/bin', LC_ALL='C', PYTHONDONTWRITEBYTECODE='1')
    require(action in ('start', 'status', 'fetch') and header['campaign'] == CAMPAIGN, 'wrong operation or campaign')
    if not enter(action, header):
        return
    if action == 'start':
        stage(header)
    else:
        if not Path('sealed.json').is_file() and action == 'status':
            print(json.dumps({'state': 'STAGING_INCOMPLETE', 'training_started': False}))
            return
        require(json.loads(Path('sealed.json').read_text()) == header, 'unsealed or different campaign')
        verify(Path('bundle'), header)
    check_work()
    if action == 'fetch':
        os.execv('/usr/bin/python3', ['python3', '-IB', 'bundle/export_run.py'])
    os.execv('/usr/bin/python3', ['python3', '-IB', 'bundle/remote.py', action])
