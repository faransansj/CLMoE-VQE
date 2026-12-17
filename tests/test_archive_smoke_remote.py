"""Linux-only synthetic source trees; no administrator entrypoint or network."""
import errno
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.sclab3 import archive_smoke_scope as scope, storage_report as report
from scripts.sclab3 import archive_smoke as _launcher  # installs the isolated local module path
from scripts.sclab3 import archive_smoke_remote as remote


class RemoteRefusals(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.parent = Path(directory.name)
        self.paths = []
        self.hashes = {}
        for rel in scope.PATHS:
            target = self.parent / 'runs' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            content = rel.encode('ascii')
            target.write_bytes(content)
            self.paths.append(target)
            self.hashes[rel] = hashlib.sha256(content).hexdigest()
        self.fd = os.open(self.parent, report.DIRECTORY)
        self.addCleanup(os.close, self.fd)
        self.sent = io.BytesIO()

    def transfer(self, ack):
        remote.transfer(report, self.fd, report.mount_id(self.fd), (os.getuid(), os.getgid()), ack, self.sent)

    def test_extra_pth_including_nonregular_entry(self):
        (self.paths[-1].parent / 'extra.pth').mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected .pth'):
            self.transfer(io.BytesIO())
        self.assertEqual(self.sent.getvalue(), b'')
        self.assertTrue(all(p.exists() for p in self.paths))

    def test_never_read_symlink_fifo_or_multilink_checkpoint(self):
        path = self.paths[-1]
        keeper = self.parent / 'unrelated'
        keeper.write_bytes(b'outside')
        path.unlink()
        for method in [lambda: path.symlink_to(keeper), lambda: os.mkfifo(path), lambda: os.link(keeper, path)]:
            with self.subTest(method=method):
                method()
                try:
                    with self.assertRaisesRegex(ValueError, 'single-link regular'):
                        self.transfer(io.BytesIO())
                    self.assertEqual(self.sent.getvalue(), b'')
                finally:
                    path.unlink()
        self.assertEqual(keeper.read_bytes(), b'outside')

    def test_active_writer_refuses_before_transfer(self):
        with self.paths[-1].open('r+b'), self.assertRaises(OSError) as error:
            self.transfer(io.BytesIO())
        self.assertIn(error.exception.errno, (errno.EAGAIN, errno.EACCES))
        self.assertEqual(self.sent.getvalue(), b'')

    def test_missing_or_wrong_ack_changes_nothing(self):
        self.hashes[scope.PATHS[-1]] = '0' * 64
        for ack in (b'', b'x' * 65537, json.dumps({'commit': self.hashes}).encode() + b'\n'):
            with self.subTest(ack_length=len(ack)), self.assertRaises(ValueError):
                self.transfer(io.BytesIO(ack))
            self.assertTrue(all(p.read_bytes() == rel.encode() for p, rel in zip(self.paths, scope.PATHS)))

    def test_replacement_at_ack_prevents_all_removal(self):
        target = self.paths[-1]
        retained = self.parent / 'retained.pth'
        other = self.parent / 'replacement'
        other.write_bytes(b'unrelated replacement checkpoint')

        class ReplaceAtAck(io.BytesIO):
            def readline(stream, size):
                target.rename(retained)
                other.rename(target)
                return super().readline(size)

        with self.assertRaisesRegex(ValueError, 'replaced'):
            self.transfer(ReplaceAtAck(json.dumps({'commit': self.hashes}).encode() + b'\n'))
        self.assertTrue(all(p.exists() for p in self.paths))
        self.assertEqual(target.read_bytes(), b'unrelated replacement checkpoint')
        self.assertEqual(retained.read_bytes(), scope.PATHS[-1].encode())
