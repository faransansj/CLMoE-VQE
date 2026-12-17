import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.sclab3 import archive_smoke  # loads the same isolated local modules as the launcher
import archive_smoke_local as local


class LocalArchiveGuards(unittest.TestCase):
    def test_directory_substitution_after_readback_withholds_ack(self):
        path = 'run/variant/snap/checkpoint.pth'
        payload = b'synthetic checkpoint'
        stream = io.BytesIO(json.dumps({'files': {path: len(payload)}}).encode() + b'\n' + payload
                            + hashlib.sha256(payload).hexdigest().encode() + b'\n')
        ack = io.BytesIO()
        with tempfile.TemporaryDirectory() as root:
            volume = os.open(root, local.DIR)
            self.addCleanup(os.close, volume)

            def substitute(fd):
                dest, = Path(root).iterdir()
                dest.rename(dest.with_name('moved'))
                dest.symlink_to(dest.with_name('moved'), target_is_directory=True)

            with patch.object(local, 'PATHS', (path,)), patch.object(local, '_sync_volume', substitute):
                with self.assertRaisesRegex(ValueError, 'directory changed'):
                    archive_smoke.receive(volume, stream, ack)
            self.assertEqual(ack.getvalue(), b'')
            self.assertEqual((Path(root) / 'moved' / path).read_bytes(), payload)

    def test_duplicate_size_refused_before_directory_creation(self):
        with tempfile.TemporaryDirectory() as root:
            volume = os.open(root, local.DIR)
            self.addCleanup(os.close, volume)
            ack = io.BytesIO()
            source = io.BytesIO(b'{"files":{"p":1,"p":2}}\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                archive_smoke.receive(volume, source, ack)
            self.assertEqual(ack.getvalue(), b'')
            self.assertFalse(os.listdir(volume))
