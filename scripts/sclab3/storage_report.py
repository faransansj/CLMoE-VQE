#!/usr/bin/python3
"""Metadata-only SCLAB3 report. Installed standalone; no arguments or configuration."""
import fcntl
import json
import os
import pwd
import stat
import struct
import sys
from contextlib import ExitStack, contextmanager

RUNS = ('scot-dual-smoke-20261102-090930-lzxb92bc',
        'scot-dual-amp-smoke-20261102-183711-dflye373')
VARIANTS = ('public', 'paper')
MAX_ENTRIES_PER_SNAP = 512  # Includes ignored entries; never emit a truncated inventory.
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def opened(name, at=None, flags=DIRECTORY):
    fd = os.open(name, flags, dir_fd=at)
    try:
        yield fd
    finally:
        os.close(fd)


def mount_id(fd):
    # st_dev alone cannot distinguish two bind mounts of the same filesystem.
    with open(f'/proc/self/fdinfo/{fd}', 'rb') as info:
        for line in info:
            if line.startswith(b'mnt_id:'):
                return int(line.split()[1])
    raise ValueError('Mount ID unavailable')


def generation(fd):
    # Same EXT4_IOC_GETVERSION ABI used when pin_storage.py created the anchor.
    size = struct.calcsize('l')
    return struct.unpack_from('=I', fcntl.ioctl(fd, 0x80007601 | size << 16, bytes(size)))[0]


def root_anchor(root):
    root_mount = mount_id(root)
    with ExitStack() as stack:
        parent = root
        for component in ('var', 'lib', 'scot-native-storage'):
            parent = stack.enter_context(opened(component, parent))
            st = os.fstat(parent)
            require(st.st_uid == 0 and not st.st_mode & 0o022 and mount_id(parent) == root_mount,
                    'Untrusted anchor directory')
        with opened('anchor.json', parent, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW) as fd:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and (st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (0, 0, 0o644)
                    and 0 < st.st_size <= 4096 and mount_id(fd) == root_mount, 'Untrusted anchor record')
            record = json.loads(os.read(fd, 4097))
    fields = ('uid', 'gid', 'dev', 'parent_ino', 'parent_generation')
    require(isinstance(record, dict) and all(type(record.get(k)) is int and record[k] >= 0 for k in fields),
            'Invalid storage identity')
    return record


def data_mount(data, device):
    st = os.fstat(data)
    require(st.st_dev == device and (st.st_uid, st.st_gid) == (0, 0), 'Unexpected /data volume')
    mid = mount_id(data)
    with open('/proc/self/mountinfo', 'rb') as info:
        for line in info:
            head, tail = line.split(b' - ', 1)
            fields = head.split()
            if int(fields[0]) == mid:
                require(fields[3:5] == [b'/', b'/data'] and tail.split()[:2] == [b'ext4', b'/dev/sdb1'],
                        'Unexpected /data mount')
                return mid
    raise ValueError('Data mount unavailable')


def verify_child(fd, mid, owner):
    st = os.fstat(fd)
    require(mount_id(fd) == mid, 'Unexpected mount below /data')
    require((st.st_uid, st.st_gid) == owner and st.st_nlink != 0, 'Unexpected storage owner or unlinked entry')
    if stat.S_ISDIR(st.st_mode):
        require(not st.st_mode & 0o002, 'World-writable storage directory')
    return st


@contextmanager
def child_directory(name, parent, mid, owner):
    # All permitted descendants belong to user. Scanning snap need not dirty its atime.
    with opened(name, parent, DIRECTORY | os.O_NOATIME) as fd:
        verify_child(fd, mid, owner)
        yield fd


def verify_parent(parent, record, device, owner):
    st = os.fstat(parent)
    require((record['uid'], record['gid']) == owner and device == record['dev'] == st.st_dev
            and (st.st_ino, generation(parent)) == (record['parent_ino'], record['parent_generation']),
            'Original /data/midori identity mismatch')


def snap_entries(snap, mid, owner):
    rows = []
    with os.scandir(snap) as entries:
        for index, entry in enumerate(entries):
            require(index < MAX_ENTRIES_PER_SNAP, 'Too many entries in checkpoint directory')
            if not entry.name.endswith('.pth'):
                continue
            # O_PATH pins metadata only, including for unreadable files, FIFOs and links.
            # Use one descriptor for both mount ID and stat; never open checkpoint content.
            with opened(entry.name, snap, os.O_PATH | os.O_NOFOLLOW) as fd:
                st = verify_child(fd, mid, owner)
                if stat.S_ISREG(st.st_mode):
                    rows.append(dict(filename=entry.name, size_bytes=st.st_size,
                                     allocated_bytes=st.st_blocks * 512, nlink=st.st_nlink))
    # These are per-name sizes, not a sum of reclaimable bytes (links may exist elsewhere).
    return sorted(rows, key=lambda row: row['filename'])


def inventory(parent, mid, owner):
    directories = {}
    with child_directory('runs', parent, mid, owner) as runs:
        for run in RUNS:
            with child_directory(run, runs, mid, owner) as pair:
                for variant in VARIANTS:
                    with child_directory(variant, pair, mid, owner) as variant_dir:
                        with child_directory('snap', variant_dir, mid, owner) as snap:
                            directories[f'{run}/{variant}/snap'] = snap_entries(snap, mid, owner)
    fs = os.fstatvfs(parent)
    return dict(directories=directories, available_bytes=fs.f_bavail * fs.f_frsize)


def report():
    require(len(sys.argv) == 1, 'No arguments accepted')
    account = pwd.getpwnam('user')
    owner = account.pw_uid, account.pw_gid
    require(owner[0] != 0 and os.getresuid() == (owner[0],) * 3, 'Must run as nonroot user account')
    with opened('/') as root:
        record = root_anchor(root)
        with opened('dev', root) as dev:
            block = os.stat('sdb1', dir_fd=dev, follow_symlinks=False)
            require(stat.S_ISBLK(block.st_mode), 'Expected /dev/sdb1 block device')
        with opened('data', root) as data:
            mid = data_mount(data, block.st_rdev)
            with child_directory('midori', data, mid, owner) as parent:
                verify_parent(parent, record, block.st_rdev, owner)
                return inventory(parent, mid, owner)


if __name__ == '__main__':
    try:
        print(json.dumps(report(), ensure_ascii=True, separators=(',', ':')))
    except (OSError, KeyError, ValueError):
        # Errors from syscalls may contain untrusted directory entries. Never relay them.
        sys.exit('SCOT_REFUSED: storage inventory unavailable')
