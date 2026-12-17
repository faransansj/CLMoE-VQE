#!/usr/bin/python3
"""SCLAB3 only. Run verified local bytes with sudo /usr/bin/python3 -I -c, no arguments."""
import ctypes
import fcntl
import json
import os
import pwd
import re
import secrets
import stat
import struct
import sys
from contextlib import ExitStack, contextmanager

BIND = '/run/scot-native-storage'
META = 'scot-native-storage'
RECORD = 'anchor.json'
DISK = '/dev/sdb1'
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
LIBC = ctypes.CDLL(None, use_errno=True)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checked(result):
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


@contextmanager
def opened(name, flags=DIRECTORY, *, at=None, mode=0o600):
    fd = os.open(name, flags, mode, dir_fd=at)
    try:
        yield fd
    finally:
        os.close(fd)


def identity(fd):
    st = os.fstat(fd)
    return st.st_dev, st.st_ino


def exact(fd, owner, group, mode):
    st = os.fstat(fd)
    need((st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (owner, group, mode),
         'Unexpected ownership or permissions on opened object')


def trusted_dir(fd):
    st = os.fstat(fd)
    need(st.st_uid == 0 and not st.st_mode & 0o022, 'Untrusted system directory')


def mount_id(fd):
    with open(f'/proc/self/fdinfo/{fd}', 'rb') as info:
        return next(int(line.split()[1]) for line in info if line.startswith(b'mnt_id:'))


def check_mount(fd, path, device, *, volume_root=False, disk=DISK):
    mid = mount_id(fd)
    with open('/proc/self/mountinfo', 'rb') as info:
        for line in info:
            head, tail = line.rstrip(b'\n').split(b' - ', 1)
            fields = head.split()
            if int(fields[0]) != mid:
                continue
            need(fields[4] == os.fsencode(path) and tail.split()[:2] == [b'ext4', os.fsencode(disk)]
                 and fields[2] == f'{os.major(device)}:{os.minor(device)}'.encode()
                 and os.fstat(fd).st_dev == device and (fields[3] == b'/') == volume_root,
                 f'{path} is not the expected ext4 mount on {disk}')
            return
    raise ValueError(f'Cannot identify mount for {path}')


@contextmanager
def create_private(parent):
    """Yield a fresh private directory FD, never a candidate selected by pathname alone."""
    name = 'scot-native-' + secrets.token_hex(16)
    # mkdirat does not return an FD. Even UID 0 and mode 0700 do not prove
    # freshness: a writer of the parent could rename some *other* root-owned
    # directory onto this name between mkdirat and openat. Watch the pinned
    # parent before creation; any competing namespace activity fails closed.
    watcher = checked(LIBC.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK))
    try:
        # IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_ONLYDIR
        wd = checked(LIBC.inotify_add_watch(watcher, f'/proc/self/fd/{parent}'.encode(), 0x010003c0))
        os.mkdir(name, 0o700, dir_fd=parent)  # EEXIST is never adopted.
        with opened(name, at=parent) as child:
            # Linux renameat(name,name) is a no-op under the parent's inode
            # lock. A rename observed by the open has now queued its inotify
            # events. Later renames cannot change the open file description.
            os.rename(name, name, src_dir_fd=parent, dst_dir_fd=parent)
            events = os.read(watcher, 65536)
            header = struct.Struct('=iIII')
            watch, mask, cookie, size = header.unpack_from(events)
            need((watch, mask, cookie) == (wd, 0x40000100, 0)  # IN_ISDIR | IN_CREATE
                 and len(events) == header.size + size
                 and events[header.size:].rstrip(b'\0') == os.fsencode(name),
                 'Private directory creation raced another change; nothing adopted')
            exact(child, os.geteuid(), os.getegid(), 0o700)
            need(mount_id(child) == mount_id(parent) and not os.listdir(child), 'Unexpected new directory')
            yield name, child
    finally:
        os.close(watcher)


def generation(fd):
    # EXT4_IOC_GETVERSION: inode generation, not ctime. Unlike an inode
    # number alone this rejects deleted/recycled ext4 directories on rebind.
    fs_ioc_getversion = 0x80007601 | (ctypes.sizeof(ctypes.c_long) << 16)
    raw = fcntl.ioctl(fd, fs_ioc_getversion, bytes(ctypes.sizeof(ctypes.c_long)))
    return struct.unpack_from('=I', raw)[0]


def verify_source(fd, record):
    need(identity(fd) == (record['dev'], record['ino']) and generation(fd) == record['generation']
         and os.fstat(fd).st_nlink > 0, 'Source is not the recorded private inode')


def read_record(meta):
    with opened(RECORD, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, at=meta) as fd:
        exact(fd, 0, 0, 0o644)
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= 4096, 'Invalid root anchor record')
        record = json.loads(os.read(fd, 4097))
    keys = {'name', 'uid', 'gid', 'dev', 'ino', 'generation', 'parent_ino', 'parent_generation'}
    need(isinstance(record, dict) and set(record) == keys
         and isinstance(record['name'], str) and re.fullmatch(r'scot-native-[0-9a-f]{32}', record['name'])
         and all(type(record[k]) is int and record[k] >= 0 for k in keys - {'name'}),
         'Invalid root anchor identity')
    return record


def save_record(meta, record):
    # Never overwrite a record, including an interrupted/invalid record. A
    # partial record requires administrator inspection, never a new allocation.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with opened(RECORD, flags, at=meta, mode=0o644) as fd:
        exact(fd, 0, 0, 0o644)
        data = (json.dumps(record, sort_keys=True) + '\n').encode()
        need(os.write(fd, data) == len(data), 'Incomplete root anchor record')
        os.fsync(fd)
    os.fsync(meta)


def mkdir_new(parent, name, mode):
    try:
        os.mkdir(name, mode, dir_fd=parent)
    except FileExistsError:
        return False
    return True


def bind_directory(source_fd, target_fd):
    """Bind open directories without canonicalizing through a shared path."""
    checked(LIBC.mount(f'/proc/self/fd/{source_fd}'.encode(), f'/proc/self/fd/{target_fd}'.encode(),
                       None, ctypes.c_ulong(4096), None))  # MS_BIND (not recursive)


def pin():
    admin = pwd.getpwnam('user')
    uid, gid = admin.pw_uid, admin.pw_gid
    need(sys.argv == ['-c'] and os.getuid() == os.geteuid() == 0 and os.getegid() == 0
         and os.environ.get('SUDO_USER') == 'user' and (uid, gid) == (1000, 1000)
         and os.uname().nodename.split('.')[0] == 'user-G5500-V7',
         'Expected SCLAB3 administrator via sudo; no arguments accepted')
    os.umask(0o022)
    with ExitStack() as stack:
        def directory(name, at=None):
            return stack.enter_context(opened(name, at=at))

        root = directory('/')
        trusted_dir(root)
        run = directory('run', root)
        trusted_dir(run)
        var = directory('var', root)
        trusted_dir(var)
        lib = directory('lib', var)
        trusted_dir(lib)
        # The recovery record must survive /run being cleared at reboot. This
        # host has /var/lib on its ext4 OS volume, not on tmpfs or the data disk.
        check_mount(root, '/', os.fstat(root).st_dev, volume_root=True, disk='/dev/sda2')
        need(mount_id(lib) == mount_id(root), '/var/lib is not on the persistent OS filesystem')
        block = os.stat(DISK, follow_symlinks=False)
        need(stat.S_ISBLK(block.st_mode), 'Expected /dev/sdb1 block device')
        device = block.st_rdev
        data = directory('data', root)
        check_mount(data, '/data', device, volume_root=True)
        exact(data, 0, 0, 0o777)

        fresh = mkdir_new(lib, META, 0o755)
        meta = directory(META, lib)
        exact(meta, 0, 0, 0o755)
        need(mount_id(meta) == mount_id(lib), 'Refusing mounted anchor metadata')
        lock = stack.enter_context(opened('lock', os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT | os.O_NONBLOCK, at=meta))
        exact(lock, 0, 0, 0o600)
        need(stat.S_ISREG(os.fstat(lock).st_mode), 'Invalid root anchor lock')
        fcntl.flock(lock, fcntl.LOCK_EX)
        if fresh:
            os.fsync(lib)
            try:
                os.stat(META, dir_fd=run, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError(f'Refusing pre-existing {BIND} without a root anchor record')
            record = None
        else:
            record = read_record(meta)
            need((record['uid'], record['gid'], record['dev']) == (uid, gid, device),
                 'Recorded owner or data device changed')

        # Reuse an active bind by its own descriptor. A rename in /data is
        # not a reason to abandon a live mount or choose another directory.
        try:
            target = directory(META, run)
        except FileNotFoundError:
            target = None
        if target is not None and mount_id(target) != mount_id(run):
            need(record is not None, 'Unrecorded mountpoint')
            check_mount(target, BIND, device)
            verify_source(target, record)
            exact(target, uid, gid, 0o700)
            return
        if target is not None:
            exact(target, 0, 0, 0o700)
            need(not os.listdir(target), 'Refusing to cover a nonempty mountpoint')

        parent = directory('midori', data)
        exact(parent, uid, gid, 0o775)
        need(mount_id(parent) == mount_id(data), 'Unexpected mount at /data/midori')
        if record is None:
            name, source = stack.enter_context(create_private(parent))
            # A writer of the parent can rmdir even a 0700 directory while
            # it is empty. Keep it nonempty before publication or handoff.
            with opened('.scot-anchor', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        at=source, mode=0o400) as keep:
                os.fsync(keep)
            os.fsync(source)
            dev, ino = identity(source)
            record = dict(name=name, uid=uid, gid=gid, dev=dev, ino=ino, generation=generation(source),
                          parent_ino=identity(parent)[1], parent_generation=generation(parent))
            os.fsync(parent)
            save_record(meta, record)
        else:
            need((identity(parent)[1], generation(parent)) == (record['parent_ino'], record['parent_generation']),
                 'Original /data/midori parent was replaced')
            source = directory(record['name'], parent)
            need(mount_id(source) == mount_id(data), 'Refusing a mount substituted for the recorded source')
        verify_source(source, record)
        if os.fstat(source).st_uid == 0:
            # First publication (or recovery after save_record, before chown).
            # Never chown a pathname, even relative to an authenticated parent.
            exact(source, 0, 0, 0o700)
            os.fchown(source, uid, gid)
            os.fsync(source)
        exact(source, uid, gid, 0o700)
        if target is None:
            os.mkdir(META, 0o700, dir_fd=run)
            target = directory(META, run)
            exact(target, 0, 0, 0o700)
        bind_directory(source, target)
        mounted = directory(META, run)
        check_mount(mounted, BIND, device)
        verify_source(mounted, record)
        exact(mounted, uid, gid, 0o700)


if __name__ == '__main__':
    try:
        pin()
    except (KeyError, OSError, ValueError) as error:
        sys.exit(f'STOP: storage not approved: {error}')
    print(f'STORAGE_PINNED: {BIND}')
