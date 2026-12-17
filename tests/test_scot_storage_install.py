import hashlib
from contextlib import ExitStack
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts.sclab3 import enable_storage_report as setup


class Retrofit(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.saved = tmp / 'login-gate.sh'
        self.active = tmp / 'active-gate'
        self.helper = tmp / 'storage-report.py'
        self.policy = tmp / 'sudo-report'
        self.report, self.gate = b'fixed report', b'new gate'
        for path, mode in ((self.saved, 0o700), (self.active, 0o755)):
            path.write_bytes(b'old gate')
            path.chmod(mode)
        stack.enter_context(mock.patch.multiple(setup, CONTROL=tmp, GATE=self.active, REPORT=self.helper,
                                                REPORT_RULE=self.policy, OLD_GATE_SHA256=hashlib.sha256(b'old gate').hexdigest()))
        # Model the already-checked host/ownership in an ordinary developer's tmpdir;
        # data, modes, publication, and interruption/reentry use real filesystem operations.
        stack.enter_context(mock.patch.object(setup, 'check_controller'))
        stack.enter_context(mock.patch.object(setup, 'file_info', side_effect=self.info))
        stack.enter_context(mock.patch.object(setup.os, 'fchown'))
        self.command = stack.enter_context(mock.patch.object(setup, 'run'))

    def info(self, path, mode, optional=False):
        if optional and not path.exists():
            return None
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode)
        return mock.Mock(st_gid=0)

    def install(self):
        setup.install(self.report, self.gate)

    def test_preflight_failure_does_not_authorize(self):
        preflight = ('/usr/bin/sudo', '-n', '-u', 'user', '--', *setup.REPORT_CMD)

        def fail(*cmd):
            if cmd == preflight:
                self.assertEqual(self.helper.read_bytes(), self.report)
                raise subprocess.CalledProcessError(1, cmd)

        self.command.side_effect = fail
        with self.assertRaises(subprocess.CalledProcessError):
            self.install()
        self.assertFalse(self.policy.exists())
        self.assertEqual(self.saved.read_bytes(), self.active.read_bytes())
        self.assertEqual(self.active.read_bytes(), b'old gate')
        self.command.side_effect = None
        self.install()
        self.assertEqual(self.policy.read_bytes(), b'scot-runner ALL=(user) NOPASSWD: NOSETENV: '
                         b'/usr/bin/python3 -ISB /var/lib/scot-native-control/storage-report.py\n')

    def test_invalid_staged_policy_is_not_visible(self):
        def validate(*cmd):
            if cmd[:2] == ('/usr/sbin/visudo', '-cf'):
                stage = Path(cmd[2])
                self.assertEqual(stage.parent, self.policy.parent)
                self.assertTrue(stage.name.startswith('.'))
                self.assertFalse(self.policy.exists())
                self.assertEqual(stage.read_bytes(), setup.RULE_BYTES)
                raise subprocess.CalledProcessError(1, cmd)

        self.command.side_effect = validate
        with self.assertRaises(subprocess.CalledProcessError):
            self.install()
        self.assertFalse(self.policy.exists())
        self.assertEqual(self.active.read_bytes(), b'old gate')

    def test_interrupted_gate_cutover_recovers_without_rewrites(self):
        atomic_replace = setup.os.replace

        def interrupt(src, dst):
            if dst == self.active:
                raise OSError('interrupted')
            atomic_replace(src, dst)

        with mock.patch.object(setup.os, 'replace', side_effect=interrupt), self.assertRaisesRegex(OSError, 'interrupted'):
            self.install()
        self.assertEqual(self.saved.read_bytes(), self.gate)
        self.assertEqual(self.active.read_bytes(), b'old gate')
        self.install()
        files = (self.saved, self.active, self.helper, self.policy)
        self.assertEqual([stat.S_IMODE(p.stat().st_mode) for p in files], [0o700, 0o755, 0o644, 0o440])
        self.assertEqual(self.active.read_bytes(), self.gate)
        with mock.patch.object(setup, 'publish') as publish:
            self.install()
        publish.assert_not_called()

    def test_unrelated_destinations_refused_before_any_publication(self):
        for path, mode in ((self.saved, 0o700), (self.active, 0o755), (self.helper, 0o644), (self.policy, 0o440)):
            with self.subTest(path=path.name):
                old = path.read_bytes() if path.exists() else None
                path.write_bytes(b'unrelated')
                path.chmod(mode)
                with mock.patch.object(setup, 'publish') as publish, self.assertRaises(ValueError):
                    self.install()
                publish.assert_not_called()
                self.command.assert_not_called()
                if old is None:
                    path.unlink()
                else:
                    path.write_bytes(old)

    def test_controller_pin_matches_reviewed_source(self):
        controller = Path(setup.__file__).parent / 'restricted/control.py'
        self.assertEqual(hashlib.sha256(controller.read_bytes()).hexdigest(), setup.CONTROL_SHA256)
