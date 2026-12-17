import hashlib
import io
import json
import os
import tempfile
import socket
import threading
import unittest
from pathlib import Path

from contextlib import ExitStack
from scripts.sclab3 import archive_smoke as launcher
from archive_smoke_scope import PATHS
from scripts.sclab3 import archive_smoke_remote as sender, storage_report as report


def line(obj):
    return json.dumps(obj).encode() + b'\n'


class BackupReceiver(unittest.TestCase):
    def exercise(self, failure):
        contents = {path: f'distinct checkpoint: {path}'.encode() for path in PATHS}
        sizes = {path: len(data) for path, data in contents.items()}
        stream = io.BytesIO(line({'files': sizes}))
        stream.seek(0, 2)
        digests = {}
        for path, data in contents.items():
            stream.write(data)
            digest = digests[path] = hashlib.sha256(data).hexdigest()
            if path == PATHS[-1] and failure == 'digest':
                digest = '0' * 64
            if path == PATHS[-1] and failure == 'disconnect':
                break
            stream.write(digest.encode() + b'\n')
        if not failure:
            stream.write(line({'removed': 84, 'available_bytes': 67890}))
        stream.seek(0)
        ack = io.BytesIO()
        with tempfile.TemporaryDirectory() as root:
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                if failure:
                    with self.assertRaises((OSError, ValueError, RuntimeError, EOFError)):
                        launcher.receive(fd, stream, ack)
                    self.assertEqual(ack.getvalue(), b'')
                else:
                    result = launcher.receive(fd, stream, ack)
                    self.assertEqual(result, {'removed': 84, 'available_bytes': 67890})
                    self.assertEqual(json.loads(ack.getvalue()), {'commit': digests})
                    dest, = Path(root).iterdir()
                    self.assertEqual({str(p.relative_to(dest)): p.read_bytes()
                                      for p in dest.rglob('*.pth')}, contents)
            finally:
                os.close(fd)

    def test_full_verified_copy(self):
        self.exercise(None)

    def test_last_digest_failure_never_authorizes_removal(self):
        self.exercise('digest')

    def test_last_digest_missing_never_authorizes_removal(self):
        self.exercise('disconnect')


class ArchiveRoundTrip(unittest.TestCase):
    def test_only_currently_verified_sources_removed(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            src, dest = root / 'source', root / 'backup'
            dest.mkdir()
            for index, path in enumerate(PATHS):
                f = src / 'runs' / path
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(f'{index}:{path}'.encode())
            log = f.parent / 'keep.log'
            log.write_text('keep')
            sfd = stack.enter_context(report.opened(src))
            dfd = stack.enter_context(report.opened(dest))
            a, b = socket.socketpair()
            for sock in (a, b):
                stack.enter_context(sock)
                sock.settimeout(15)
            remote = stack.enter_context(a.makefile('rwb'))
            local = stack.enter_context(b.makefile('rwb'))
            errors = []

            def send():
                try:
                    sender.transfer(report, sfd, report.mount_id(sfd),
                                    (os.getuid(), src.stat().st_gid), remote, remote)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    a.shutdown(socket.SHUT_WR)

            thread = threading.Thread(target=send, daemon=True)
            thread.start()
            try:
                receipt = launcher.receive(dfd, local, local)
            finally:
                b.shutdown(socket.SHUT_WR)
                thread.join(15)
                if errors:
                    raise errors[0]
            self.assertFalse(thread.is_alive())
            self.assertEqual(receipt['removed'], 84)
            self.assertEqual(list(src.rglob('*.pth')), [])
            self.assertEqual(log.read_text(), 'keep')
            archive, = dest.iterdir()
            for index, path in enumerate(PATHS):
                self.assertEqual((archive / path).read_bytes(), f'{index}:{path}'.encode())
