"""SCLAB3 half of the fixed smoke archive protocol. Run only via archive_smoke.py."""
import errno
import fcntl
import grp
import hashlib
import json
import os
import pwd
import signal
import stat
import sys
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType

from archive_smoke_scope import CHUNK, NAMES, PATHS, RUNS, VARIANTS

PIN = os.O_PATH | os.O_NOFOLLOW
REPORT = Path('/var/lib/scot-native-control/storage-report.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def installed_report():
    # The control directory is searchable, but not listable, by user. Its entire
    # path must be root-controlled before we read executable Python from it.
    for path in reversed(REPORT.parents):
        st = path.lstat()
        require(stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022,
                'Untrusted storage report directory')
    st = REPORT.lstat()
    require(stat.S_ISREG(st.st_mode) and (st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (0, 0, 0o644),
            'Untrusted storage report helper')
    report = ModuleType('installed_storage_report')
    exec(compile(REPORT.read_bytes(), str(REPORT), 'exec'), report.__dict__)
    require((report.RUNS, report.VARIANTS) == (RUNS, VARIANTS), 'Incompatible storage report scope')
    return report


def private_group(owner):
    uid, gid = owner
    accounts = pwd.getpwall()
    permitted = {u.pw_name for u in accounts if u.pw_uid in (0, uid)}
    return (set(grp.getgrgid(gid).gr_mem) <= permitted and
            all(u.pw_name in permitted or gid not in os.getgrouplist(u.pw_name, u.pw_gid)
                for u in accounts))


def safe_directories(report, directories, mid, owner):
    group_private = None
    for directory in directories:
        st = report.verify_child(directory, mid, owner)
        if st.st_mode & 0o020:
            if group_private is None:
                group_private = private_group(owner)
            require(group_private, 'Shared group can modify the checkpoint directory tree')
            # The group mode bits are the ACL *mask* on ext4: named users and
            # named groups can have rights even when the owning group is private.
            try:
                os.getxattr(directory, 'system.posix_acl_access')
            except OSError as exc:
                if exc.errno != errno.ENODATA:
                    raise
            else:
                raise ValueError('Extended write ACL on checkpoint directory tree')


def names_in(report, snap):
    found = set()
    with report.opened('.', snap) as fresh, os.scandir(fresh) as entries:
        for index, entry in enumerate(entries):
            require(index < report.MAX_ENTRIES_PER_SNAP, 'Oversized checkpoint directory')
            if entry.name.endswith('.pth'):
                found.add(entry.name)
    require(found == set(NAMES), 'Missing or unexpected .pth entry in a checkpoint directory')


def stamp(st):
    return (st.st_dev, st.st_ino, st.st_uid, st.st_gid, st.st_mode, st.st_nlink,
            st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def unchanged(fd, original):
    require(fcntl.fcntl(fd, fcntl.F_GETLEASE) == fcntl.F_RDLCK and stamp(os.fstat(fd)) == original,
            'Checkpoint changed or a writer requested access')


def check_entry(report, snap, name, fd, original, mid, owner):
    with report.opened(name, snap, PIN) as current:
        require(stamp(report.verify_child(current, mid, owner)) == original, 'Checkpoint entry replaced')
    unchanged(fd, original)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), 'Repeated key in verification acknowledgment')
    return obj


def send(writer, data):
    require(writer.write(data) == len(data), 'Incomplete transfer write')


def send_json(writer, obj):
    send(writer, json.dumps(obj, separators=(',', ':')).encode('ascii') + b'\n')
    writer.flush()


def transfer(report, parent_fd, mount_id, owner, reader, writer):
    """Transfer from an already anchored midori dirfd using binary protocol streams."""
    mid = mount_id
    removed = 0
    with ExitStack() as dirs:
        edges = []

        def directory(parent, name):
            fd = dirs.enter_context(report.child_directory(name, parent, mid, owner))
            edges.append((parent, name, fd))
            return fd

        runs = directory(parent_fd, 'runs')
        snaps = {}
        for run in RUNS:
            pair = directory(runs, run)
            for variant in VARIANTS:
                snap = directory(directory(pair, variant), 'snap')
                fcntl.flock(snap, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snaps[f'{run}/{variant}/snap'] = snap

        def check_tree():
            safe_directories(report, [parent_fd, *(fd for _, _, fd in edges)], mid, owner)
            for parent, name, fd in edges:
                with report.opened(name, parent, PIN | os.O_DIRECTORY) as named:
                    st = report.verify_child(named, mid, owner)
                    require(os.path.samestat(st, os.fstat(fd)), 'Checkpoint directory moved')
            for snap in snaps.values():
                names_in(report, snap)

        check_tree()
        with ExitStack() as files:
            pinned = {}
            sizes = {}
            for path in PATHS:
                prefix, name = path.rsplit('/', 1)
                snap = snaps[prefix]
                # Never follow an untrusted entry or open a FIFO/device as data.
                # procfs reopens the *verified inode*, not the mutable file name.
                with report.opened(name, snap, PIN) as pin:
                    st = report.verify_child(pin, mid, owner)
                    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'Not a single-link regular checkpoint')
                    original = stamp(st)
                    fd = files.enter_context(report.opened(f'/proc/self/fd/{pin}', flags=os.O_RDONLY | os.O_NOATIME))
                # A kernel read lease refuses existing writers and delays new
                # opens for writing. A pending or timed-out break fails GETLEASE.
                # SIGURG (normally ignored) avoids SIGIO's process-killing default.
                fcntl.fcntl(fd, fcntl.F_SETSIG, signal.SIGURG)
                fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_RDLCK)
                unchanged(fd, original)
                pinned[path] = (snap, name, fd, original)
                sizes[path] = st.st_size

            send_json(writer, {'files': sizes})
            digests = {}
            for path, (_, _, fd, original) in pinned.items():
                unchanged(fd, original)
                digest = hashlib.sha256()
                remaining = sizes[path]
                while remaining:
                    block = os.read(fd, min(CHUNK, remaining))
                    require(block, 'Checkpoint truncated during transfer')
                    send(writer, block)
                    digest.update(block)
                    remaining -= len(block)
                unchanged(fd, original)
                digests[path] = digest.hexdigest()
                send(writer, digests[path].encode('ascii') + b'\n')
            writer.flush()

            ack = reader.readline(65537)
            require(len(ack) <= 65536 and ack.endswith(b'\n'), 'Missing or oversized verification acknowledgment')
            require(json.loads(ack.decode('ascii'), object_pairs_hook=unique_object) == {'commit': digests},
                    'Archive did not acknowledge the complete digest manifest')

            check_tree()
            for entry in pinned.values():
                check_entry(report, *entry, mid, owner)
            # Only now is *any* removal permitted. Pinned, privately writable
            # snap dirs exclude other users from swapping names under unlinkat.
            for snap, name, fd, original in pinned.values():
                check_entry(report, snap, name, fd, original, mid, owner)
                os.unlink(name, dir_fd=snap)
                removed += 1
                require(os.fstat(fd).st_nlink == 0, 'Removed checkpoint identity did not match')
            for snap in snaps.values():
                os.fsync(snap)
        # Release all read descriptors/leases before measuring reclaimed space.
        fs = os.fstatvfs(parent_fd)
        send_json(writer, {'removed': removed, 'available_bytes': fs.f_bavail * fs.f_frsize})


def main():
    require(len(sys.argv) == 1, 'No arguments accepted')
    account = pwd.getpwnam('user')
    owner = account.pw_uid, account.pw_gid
    require(owner[0] != 0 and os.getresuid() == (owner[0],) * 3 and
            os.uname().nodename.split('.')[0] == 'user-G5500-V7', 'Expected nonroot SCLAB3 user')
    report = installed_report()
    with report.opened('/') as root:
        record = report.root_anchor(root)
        with report.opened('dev', root) as dev:
            block = os.stat('sdb1', dir_fd=dev, follow_symlinks=False)
            require(stat.S_ISBLK(block.st_mode), 'Expected /dev/sdb1 block device')
        with report.opened('data', root) as data:
            mid = report.data_mount(data, block.st_rdev)
            with report.child_directory('midori', data, mid, owner) as parent:
                report.verify_parent(parent, record, block.st_rdev, owner)
                transfer(report, parent, mid, owner, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, KeyboardInterrupt) as exc:
        sys.exit(f'ARCHIVE_STOPPED: {exc}. Keep the backup. If commit was sent, removal may be partial; '
                 'compare the durable manifest with a fresh storage-report before taking further action.')
