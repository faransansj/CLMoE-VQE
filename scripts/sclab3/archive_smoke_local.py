"""Local half of the interactive checkpoint archive; never unlinks or overwrites."""
import ctypes
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone

from archive_smoke_scope import CHUNK, PATHS

MOUNT = '/run/media/midori/BackUp'
UUID = '866415EF6415E2AB'
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
MARGIN = 128 << 20


def _mount_id(fd):
    with open(f'/proc/self/fdinfo/{fd}') as info:
        for line in info:
            if line.startswith('mnt_id:'):
                return int(line.split(':')[1])
    raise RuntimeError('cannot identify mount of directory descriptor')


@contextmanager
def _directory(path):
    """Reopen the absolute name, refusing links in *any* component."""
    if not os.path.isabs(path):
        raise ValueError('expected absolute backup path')
    with ExitStack() as stack:
        fd = os.open('/', DIR)
        stack.callback(os.close, fd)
        for part in path.split('/')[1:]:
            if not part or part in ('.', '..'):
                raise ValueError('unexpected backup path component')
            fd = os.open(part, DIR, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


@contextmanager
def backup_volume():
    """Pin the exact local NTFS mount before SSH is started. Never create a mountpoint."""
    with _directory(MOUNT) as fd:
        data = subprocess.check_output(['findmnt', '--json', '--mountpoint', MOUNT,
                                        '--output', 'TARGET,FSTYPE,UUID,ID'])
        mounts = json.loads(data)['filesystems']
        if (len(mounts) != 1 or mounts[0]['target'] != MOUNT or mounts[0]['fstype'] != 'ntfs3'
                or mounts[0]['uuid'] != UUID or int(mounts[0]['id']) != _mount_id(fd)):
            raise ValueError('expected the pinned BackUp NTFS volume, refusing transfer')
        yield fd


def _sync_volume(fd):
    # Linux syncfs includes directory entries on NTFS and reports writeback errors.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syncfs(fd) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate protocol key')
    return result


def _message(source, fields):
    line = source.readline(65537)
    if len(line) > 65536 or not line.endswith(b'\n'):
        raise ValueError('truncated or oversized server message')
    obj = json.loads(line.decode('ascii'), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != fields:
        raise ValueError('unexpected server message')
    return obj


def _stamp(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _status(text):
    print(text, file=sys.stderr, flush=True)


def receive(volume, source, ack):
    """Receive on binary streams. Production passes only backup_volume()'s mount fd."""
    base = os.readlink(f'/proc/self/fd/{volume}')
    mount_id = _mount_id(volume)
    sizes = _message(source, {'files'})['files']
    if (not isinstance(sizes, dict) or sizes.keys() != set(PATHS)
            or any(type(n) is not int or n <= 0 for n in sizes.values())):
        raise ValueError('unexpected checkpoint inventory')
    space = os.fstatvfs(volume)
    required = sum(sizes.values()) + MARGIN
    if space.f_bavail * space.f_frsize < required:
        raise OSError(f'backup needs {required} free bytes including safety margin')

    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name = f'scot-smoke-{now}-{secrets.token_hex(8)}'
    archive = os.path.join(base, name)
    with ExitStack() as stack:
        def mkdir(parent, leaf):
            os.mkdir(leaf, mode=0o700, dir_fd=parent)
            fd = os.open(leaf, DIR, dir_fd=parent)
            stack.callback(os.close, fd)
            if _mount_id(fd) != mount_id:
                raise ValueError('archive directory crosses mount boundary')
            return fd

        dirs = {'': mkdir(volume, name)}
        _status(f'Preserve this backup, including on interruption: {archive}')
        expected = {'': {'manifest.json'}}
        stamps, digests = {}, {}
        for i, path in enumerate(PATHS, 1):
            parent = ''
            *parts, leaf = path.split('/')
            for part in parts:
                child = os.path.join(parent, part)
                if child not in dirs:
                    dirs[child] = mkdir(dirs[parent], part)
                    expected[parent].add(part)
                    expected[child] = set()
                parent = child
            expected[parent].add(leaf)
            _status(f'Copy {i}/{len(PATHS)} ({sizes[path]:,} bytes): {path}')
            fd = os.open(leaf, CREATE, 0o600, dir_fd=dirs[parent])
            with os.fdopen(fd, 'wb') as out:
                remaining = sizes[path]
                while remaining:
                    block = source.read(min(remaining, CHUNK))
                    if not block:
                        raise EOFError(f'incomplete checkpoint: {path}')
                    out.write(block)
                    remaining -= len(block)
                out.flush()
                os.fsync(fd)
                stamps[path] = _stamp(os.fstat(fd))
            digest = source.readline(66)
            if not re.fullmatch(rb'[0-9a-f]{64}\n', digest):
                raise ValueError(f'invalid server digest: {path}')
            digests[path] = digest[:-1].decode('ascii')

        for i, path in enumerate(PATHS, 1):
            parent, leaf = os.path.split(path)
            _status(f'Read-back {i}/{len(PATHS)}: {path}')
            fd = os.open(leaf, READ, dir_fd=dirs[parent])
            with os.fdopen(fd, 'rb') as src:
                st = os.fstat(fd)
                if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size != sizes[path]
                        or _stamp(st) != stamps[path]):
                    raise ValueError(f'archived file changed: {path}')
                digest = hashlib.sha256()
                while block := src.read(CHUNK):
                    digest.update(block)
                if digest.hexdigest() != digests[path] or _stamp(os.fstat(fd)) != stamps[path]:
                    raise ValueError(f'read-back verification failed: {path}')

        manifest = json.dumps({p: {'size': sizes[p], 'sha256': digests[p]} for p in PATHS},
                              sort_keys=True, indent=2).encode('ascii') + b'\n'
        fd = os.open('manifest.json', CREATE, 0o600, dir_fd=dirs[''])
        with os.fdopen(fd, 'wb') as out:
            out.write(manifest)
            out.flush()
            os.fsync(fd)
            stamps['manifest.json'] = _stamp(os.fstat(fd))
        _sync_volume(volume)
        fd = os.open('manifest.json', READ, dir_fd=dirs[''])
        with os.fdopen(fd, 'rb') as src:
            if _stamp(os.fstat(fd)) != stamps['manifest.json'] or src.read(len(manifest) + 1) != manifest:
                raise ValueError('manifest read-back failed')

        # Revalidate pathname -> pinned object after the slow operations, just before ACK.
        with _directory(base) as current:
            if not os.path.samestat(os.fstat(current), os.fstat(volume)) or _mount_id(current) != mount_id:
                raise ValueError('backup mount was replaced')
        for key, fd in dirs.items():
            parent, leaf = os.path.split(key)
            entry = os.stat(leaf or name, dir_fd=dirs[parent] if key else volume, follow_symlinks=False)
            # Fresh directory description: do not inherit an enumeration cursor
            # from an fd pinned before the archive entries existed (notably btrfs).
            listing = os.open('.', DIR, dir_fd=fd)
            try:
                found = set(os.listdir(listing))
            finally:
                os.close(listing)
            if not os.path.samestat(entry, os.fstat(fd)) or found != expected[key]:
                raise ValueError(f'archive directory changed: {key or name}')
        for path, stamp in stamps.items():
            parent, leaf = os.path.split(path)
            if _stamp(os.stat(leaf, dir_fd=dirs[parent], follow_symlinks=False)) != stamp:
                raise ValueError(f'archive entry changed: {path}')

        _status(f'Verified local archive: {archive}. Sending removal authorization. If interrupted now, '
                'keep the backup and compare its manifest with the remaining remote files before any retry.')
        message = json.dumps({'commit': digests}, separators=(',', ':')).encode('ascii') + b'\n'
        if ack.write(message) != len(message):
            raise OSError('incomplete authorization write')
        ack.flush()
        receipt = _message(source, {'removed', 'available_bytes'})
        if (type(receipt['removed']) is not int or receipt['removed'] != len(PATHS)
                or type(receipt['available_bytes']) is not int or receipt['available_bytes'] < 0
                or source.read(1)):
            raise ValueError('invalid final removal receipt')
        return receipt
