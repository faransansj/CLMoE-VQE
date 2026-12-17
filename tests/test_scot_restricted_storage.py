import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from scripts.sclab3.restricted.prepare import copy_new
from scripts.sclab3.restricted import pin_storage as storage
from scripts.sclab3.restricted import control


class SourceTransfer(unittest.TestCase):
    def test_only_regular_real_inputs_are_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / 'transfer'
            source.mkdir()
            (source / 'hash-verified').write_bytes(b'input')
            private = root / 'private'
            copy_new(source / 'hash-verified', private / 'copy', expected_size=5)
            self.assertEqual((private / 'copy').read_bytes(), b'input')
            (root / 'alias').symlink_to(source, target_is_directory=True)
            (source / 'alias').symlink_to(source / 'hash-verified')
            for path in (root / 'alias/hash-verified', source / 'alias'):
                with self.subTest(path=path), self.assertRaises(OSError):
                    copy_new(path, private / 'rejected')
                self.assertFalse((private / 'rejected').exists())

    def test_rejected_size_never_opens_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root / 'source'
            data.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'size'):
                copy_new(data, root / 'output', expected_size=99)
            self.assertFalse((root / 'output').exists())


class DisplayContext(unittest.TestCase):
    def test_verified_display_binary_never_excuses_compute_or_large_context(self):
        for kind, mib, accepted in [('G', 6, True), ('C', 6, False), ('C+G', 6, False), ('G', 17, False)]:
            xml = control.ET.fromstring(f'<processes><process_info><pid>2421</pid><type>{kind}</type>'
                                        f'<process_name>/usr/bin/gnome-shell</process_name>'
                                        f'<used_memory>{mib} MiB</used_memory></process_info></processes>')
            with self.subTest(kind=kind, mib=mib), mock.patch.object(control, '_verified_display_exe', return_value=True):
                self.assertEqual(control.idle_processes(xml), accepted)


class SudoPolicy(unittest.TestCase):
    def test_listing_outcome_is_not_its_exit_status(self):
        denial = f'User scot-runner is not allowed to run sudo on {os.uname().nodename}.\n'
        grant = 'User scot-runner may run the following commands:\n    (root) NOPASSWD: /usr/bin/id\n'
        for rc, listing, allowed in (
                (0, denial, True), (1, denial, True), (0, grant, False),
                (0, denial + grant, False), (1, '', False),
                (1, 'sudo: policy lookup failed\n', False), (2, denial, False),
                (0, denial.replace('scot-runner', 'other-user'), False)):
            with self.subTest(rc=rc, listing=listing), mock.patch.object(
                    control.sp, 'run', return_value=subprocess.CompletedProcess([], rc, stdout=listing)):
                if allowed:
                    control.require_no_runner_sudo()
                else:
                    with self.assertRaises(RuntimeError):
                        control.require_no_runner_sudo()


class RuntimeSelection(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SCOT_TEST_RELEASE_DOWNLOAD') == '1', 'downloads pinned Linux x86_64 releases')
    def test_runtime_bootstraps_without_curl(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/sclab3/restricted/install-runtime.sh'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, stage, runtime = (root / p for p in ('bin', 'stage', 'runtime'))
            for path in (tools, stage, runtime):
                path.mkdir()
            for name in ('python3', 'sha256sum', 'tar', 'gzip', 'chmod', 'rm'):
                (tools / name).symlink_to(shutil.which(name))
            subprocess.run([shutil.which('bash'), script, stage, runtime], check=True,
                           env={**os.environ, 'HOME': tmp, 'PATH': str(tools)})
            for exe, version in ((runtime / 'bin/python3.10', 'Python 3.10.21'), (stage / 'uv', 'uv 0.13.7')):
                self.assertIn(version, subprocess.check_output([exe, '--version'], text=True))

    def test_shared_home_selects_private_wheels_without_a_home_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            shared = Path(tmp) / 'home'
            shared.mkdir(mode=0o777)
            shared.chmod(0o777)
            stack.enter_context(mock.patch.object(control, 'OLD_SITE', shared / 'absent-site'))
            stack.enter_context(mock.patch.object(control, 'BIND', Path('/proc')))
            stack.enter_context(mock.patch.object(control, 'check_disk'))
            stack.enter_context(mock.patch.object(control.pwd, 'getpwnam', return_value=SimpleNamespace(pw_uid=1000)))
            stack.enter_context(mock.patch.object(control.os, 'geteuid', return_value=1000))
            result = io.StringIO()
            with redirect_stdout(result), redirect_stderr(io.StringIO()):
                control.installer('select-base')
            self.assertEqual(result.getvalue().strip(), 'private')


def check_live_bind():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'physical'
        source.mkdir()
        alias = root / 'alias'
        alias.mkdir()
        with ExitStack() as stack:
            directory = lambda p: stack.enter_context(storage.opened(p))
            name, child = stack.enter_context(storage.create_private(directory(source)))
            storage.bind_directory(child, directory(alias))
            try:
                (source / name).rename(root / 'moved')
                (source / name).mkdir()
                (alias / 'fold').write_bytes(b'output')
                if ((root / 'moved/fold').read_bytes() != b'output'
                        or (source / name / 'fold').exists()
                        or not os.path.samestat(alias.stat(), os.fstat(child))):
                    raise AssertionError('mount no longer addresses original storage')
            finally:
                subprocess.run(['umount', '--', alias], check=True)


class PinnedStorage(unittest.TestCase):
    def test_concurrent_directory_activity_is_not_adopted(self):
        mkdir = os.mkdir
        with tempfile.TemporaryDirectory() as tmp, storage.opened(tmp) as parent:
            def competing_create(name, mode, *, dir_fd):
                mkdir(name, mode, dir_fd=dir_fd)
                mkdir('unrelated', 0o700, dir_fd=dir_fd)

            with mock.patch.object(storage.os, 'mkdir', competing_create):
                with self.assertRaisesRegex(ValueError, 'creation raced'), storage.create_private(parent):
                    self.fail('unexpectedly adopted storage')

    def test_writes_stay_on_bound_inode_after_directory_rename(self):
        if not shutil.which('unshare') or not shutil.which('umount'):
            self.skipTest('Linux mount namespace utilities unavailable')
        result = subprocess.run(['unshare', '-Ur', '-m', '--propagation', 'private', '--',
                                 sys.executable, '-B', '-c',
                                 'from test_scot_restricted_storage import check_live_bind; check_live_bind()'],
                                env={**os.environ, 'PYTHONPATH': os.pathsep.join(
                                    str(p) for p in (Path(__file__).resolve().parent,
                                                     Path(__file__).resolve().parents[1]))},
                                text=True, capture_output=True)
        if 'unshare: unshare failed: Operation not permitted' in result.stderr:
            self.skipTest('user namespace creation denied')
        self.assertEqual(result.returncode, 0, result.stderr)
