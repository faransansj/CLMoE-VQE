import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.sclab3 import storage_report as report


class StorageInventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.parent = self.base / 'midori'
        self.keys = [f'{run}/{variant}/snap' for run in (
            'scot-dual-smoke-20261102-090930-lzxb92bc', 'scot-dual-amp-smoke-20261102-183711-dflye373')
                     for variant in ('public', 'paper')]
        for key in self.keys:
            (self.parent / 'runs' / key).mkdir(parents=True)
        self.snap = self.parent / 'runs' / self.keys[0]
        self.owner = os.getuid(), self.snap.stat().st_gid

    def inventory(self):
        with report.opened(self.parent) as parent:
            return report.inventory(parent, report.mount_id(parent), self.owner)

    def test_only_immediate_regular_checkpoints_with_exact_names_and_link_counts(self):
        name = os.fsdecode(b'-a\xff\n".pth')
        checkpoint = self.snap / name
        with checkpoint.open('wb') as f:
            f.truncate(1 << 20)  # Use allocated blocks, not rounded apparent size.
        os.link(checkpoint, self.base / 'outside-hardlink')
        (self.snap / 'nested.pth').mkdir()
        (self.snap / 'nested.pth' / 'unapproved.pth').touch()
        (self.snap / 'training.log').touch()
        outside = self.base / 'private.pth'
        outside.touch()
        (self.snap / 'alias.pth').symlink_to(outside)
        os.mkfifo(self.snap / 'pipe.pth')
        (self.parent / 'runs' / 'other-run').symlink_to(self.base, target_is_directory=True)
        (self.parent / 'runs' / self.keys[1] / 'empty.pth').touch()

        real_open = os.open

        def metadata_only(path, flags, **kwargs):
            if os.fsdecode(path).endswith('.pth'):
                self.assertEqual(flags, os.O_PATH | os.O_NOFOLLOW)
            return real_open(path, flags, **kwargs)

        with mock.patch.object(report.os, 'open', metadata_only):
            result = self.inventory()
        self.assertEqual(set(result['directories']), set(self.keys))
        rows = result['directories'][self.keys[0]]
        self.assertEqual(rows, [dict(filename=name, size_bytes=1 << 20,
                                     allocated_bytes=checkpoint.stat().st_blocks * 512, nlink=2)])
        self.assertEqual(os.fsencode(json.loads(json.dumps(rows))[0]['filename']), os.fsencode(name))
        self.assertEqual(result['directories'][self.keys[1]], [dict(filename='empty.pth', size_bytes=0,
                                                                    allocated_bytes=0, nlink=1)])
        self.assertEqual(result['directories'][self.keys[2]], [])
        self.assertEqual(result['directories'][self.keys[3]], [])
        self.assertIs(type(result['available_bytes']), int)
        self.assertGreaterEqual(result['available_bytes'], 0)

    def test_refuses_symlink_in_fixed_directory_chain(self):
        self.snap.rename(self.base / 'outside')
        self.snap.symlink_to(self.base / 'outside', target_is_directory=True)
        with self.assertRaises(OSError):
            self.inventory()

    def test_refuses_same_device_mount_on_directory_or_checkpoint(self):
        checkpoint = self.snap / 'bound.pth'
        checkpoint.touch()
        real_mount_id = report.mount_id
        for path in (self.snap.parent, checkpoint):
            with self.subTest(path=path):
                target = path.stat()

                def bind_mount_id(fd):
                    return -1 if os.path.samestat(target, os.fstat(fd)) else real_mount_id(fd)

                with mock.patch.object(report, 'mount_id', bind_mount_id), self.assertRaisesRegex(ValueError, 'mount'):
                    self.inventory()

    def test_refuses_foreign_owner_and_world_writable_directory(self):
        with report.opened(self.snap) as fd, self.assertRaisesRegex(ValueError, 'owner'):
            report.verify_child(fd, report.mount_id(fd), (self.owner[0] + 1, self.owner[1]))
        self.snap.chmod(0o777)
        with self.assertRaisesRegex(ValueError, 'World-writable'):
            self.inventory()

    def test_refuses_overflow_even_from_filtered_names(self):
        (self.snap / 'a.log').touch()
        (self.snap / 'b.log').touch()
        with mock.patch.object(report, 'MAX_ENTRIES_PER_SNAP', 1), self.assertRaisesRegex(ValueError, 'Too many'):
            self.inventory()

    def test_parent_device_inode_and_generation_must_match_root_record(self):
        with report.opened(self.parent) as fd, mock.patch.object(report, 'generation', return_value=11):
            st = os.fstat(fd)
            record = dict(dev=st.st_dev, parent_ino=st.st_ino, parent_generation=11,
                          uid=self.owner[0], gid=self.owner[1])
            report.verify_parent(fd, record, st.st_dev, self.owner)
            for field in record:
                changed = {**record, field: record[field] + 1}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'identity'):
                    report.verify_parent(fd, changed, st.st_dev, self.owner)

    def test_cli_rejects_arguments_root_and_other_users_before_opening_storage(self):
        account = SimpleNamespace(pw_uid=1000, pw_gid=1000)
        for args, ids in ((['/tmp'], (1000,) * 3), (['--help'], (1000,) * 3),
                          ([], (0,) * 3), ([], (42,) * 3), ([], (1000, 1000, 0))):
            with self.subTest(args=args, ids=ids), mock.patch.object(report.sys, 'argv', ['report'] + args), \
                    mock.patch.object(report.pwd, 'getpwnam', return_value=account), \
                    mock.patch.object(report.os, 'getresuid', return_value=ids), mock.patch.object(report, 'opened') as op:
                with self.assertRaises(ValueError):
                    report.report()
                op.assert_not_called()
