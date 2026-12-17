"""Local stdlib regression: exercise the script's __main__ with synthetic host and GPU data."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace as NS
import unittest
from unittest.mock import call, mock_open, patch
import xml.etree.ElementTree as ET


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/sclab3/xattn_o_v1/preflight.py'
ENTRYPOINT = compile(SCRIPT.read_bytes(), str(SCRIPT), 'exec')
UUID = 'GPU-12345678-1234-1234-1234-123456789012'
SHELL = '/usr/bin/gnome-shell'
LIVE = NS(st_dev=2, st_ino=65)
PINNED_DIGEST = 'eb386ccf4cf786e8400e0f769abd7882143a39b0bd1919b35d67756aa30a5d3d'


def gpu(minor, *, name='NVIDIA L40S', used='64 MiB', util='0 %', processes=(), uuid=UUID):
    node = ET.Element('gpu')
    for tag, value in [('product_name', name), ('minor_number', str(minor)), ('uuid', uuid)]:
        ET.SubElement(node, tag).text = value
    ET.SubElement(ET.SubElement(node, 'fb_memory_usage'), 'used').text = used
    ET.SubElement(ET.SubElement(node, 'utilization'), 'gpu_util').text = util
    if processes is not None:
        items = ET.SubElement(node, 'processes')
        for kind, executable, memory in processes:
            item = ET.SubElement(items, 'process_info')
            for tag, value in [('type', kind), ('process_name', executable),
                               ('pid', '7654321'), ('used_memory', memory)]:
                ET.SubElement(item, tag).text = value
    return node


def cli(*gpus, device_major=195, executable=PermissionError(), trusted=LIVE,
        owner=FileNotFoundError(), target=SHELL+' (deleted)', pinned=False, opens=0, owner_reads=0):
    root = ET.Element('nvidia_smi_log')
    ET.SubElement(root, 'driver_version').text = 'synthetic'
    root.extend(gpus)

    def command(argv, **kwargs):
        if argv == ['findmnt', '-rn', '-o', 'TARGET,FSTYPE', '-M', '/data']:
            return '/data ext4\n'
        if argv == ['nvidia-smi', '-q', '-x']:
            return ET.tostring(root)
        raise AssertionError(argv)

    def lstat(path):
        if str(path) == '/data/midori':
            return NS(st_dev=2, st_ino=1, st_mode=stat.S_IFDIR, st_uid=1000)
        if path.name == 'nvidiactl':
            return NS(st_mode=stat.S_IFCHR, st_rdev=os.makedev(195, 255))
        return NS(st_mode=stat.S_IFCHR, st_rdev=os.makedev(device_major, int(path.name[6:])))

    stdout = io.StringIO()
    with contextlib.ExitStack() as stack:
        def replace(target, **kwargs):
            return stack.enter_context(patch(target, **kwargs))

        replace('socket.gethostname', return_value='user-G5500-V7')
        replace('os.getuid', return_value=1000)
        accounts = {1000: 'user', 123: 'gdm', 124: 'private-login'}
        replace('pwd.getpwuid', side_effect=lambda uid: NS(pw_name=accounts[uid]))
        replace('pathlib.Path.lstat', new=lstat)
        replace('pathlib.Path.resolve', new=lambda p: p)
        replace('pathlib.Path.stat', new=lambda p: NS(st_dev={'/': 1, '/data': 2}[str(p)]))
        replace('os.access', return_value=True)
        replace('os.statvfs', return_value=NS(f_bavail=17, f_frsize=1 << 30))
        replace('subprocess.check_output', side_effect=command)

        def file_stat(path):
            value = {SHELL: trusted, '/proc/7654321': owner}[path]
            if isinstance(value, Exception):
                raise value
            return value

        file = mock_open(read_data=b'x' * 27264)
        file.return_value.fileno.return_value = 7
        if isinstance(executable, Exception):
            file.side_effect = executable
        replace('builtins.open', new=file)
        replace('os.fstat', return_value=executable)
        metadata = replace('os.stat', side_effect=file_stat)
        replace('os.readlink', side_effect=lambda path: {'/proc/self/fd/7': target}[path])
        if pinned:
            # Model the known build's digest without needing the binary on this host.
            digest = replace('hashlib.sha256', return_value=NS(hexdigest=lambda: PINNED_DIGEST))
        stack.enter_context(contextlib.redirect_stdout(stdout))
        status = 0
        try:
            exec(ENTRYPOINT, {'__name__': '__main__'})
        except SystemExit as ex:
            status = ex.code
        assert file.call_args_list == [call('/proc/7654321/exe', 'rb')] * opens
        assert sum(c.args == ('/proc/7654321',) for c in metadata.call_args_list) == owner_reads
        if pinned:
            digest.assert_called_once_with(b'x' * 27264)
            file.return_value.read.assert_called_once_with(27265)
    return status, json.loads(stdout.getvalue())


class PreflightTest(unittest.TestCase):
    def test_rejections_are_specific_without_process_details(self):
        private = '/home/someone/private-command'
        status, report = cli(
            gpu(0, used='65 MiB', util='7 %', processes=[('C+G', private, '40 MiB')]),
            gpu(1, processes=[('G', private, '2 MiB')]),
            gpu(2, processes=[('G', SHELL, '16 MiB')]),
            gpu(3, used='N/A', util='00 %', processes=None),
            gpu(4, processes=[('G', SHELL, '17 MiB')]),
            gpu(5, processes=[('N/A', private, 'N/A')]),
            opens=1, owner_reads=1,
        )
        self.assertEqual(status, 1)
        self.assertIs(report['ok'], False)
        self.assertEqual(report['error'], 'No available L40S passed the native compute/graphics/0%/64-MiB checks')
        self.assertEqual(report['omitted_gpus'], 0)
        rows = report['rejected_gpus']
        self.assertEqual(rows[0], dict(minor=0, name='NVIDIA L40S', used_mib=65, util_pct=7,
                                       reasons=['compute_process', 'memory_over_64_mib', 'utilization_nonzero']))
        self.assertEqual([r['reasons'] for r in rows[1:]], [
            ['graphics_not_allowlisted'], ['graphics_unverified'],
            ['memory_unknown', 'process_telemetry_unknown', 'utilization_unknown'],
            ['graphics_not_allowlisted'], ['process_telemetry_unknown']])
        self.assertIsNone(rows[3]['used_mib'])
        self.assertIsNone(rows[3]['util_pct'])
        for secret in (private, SHELL, '7654321', UUID):
            self.assertNotIn(secret, json.dumps(report))

    def test_idle_boundary_including_verified_graphics(self):
        status, report = cli(gpu(0, used='65 MiB'), gpu(1, name='L40S'),
                             gpu(2, processes=[('G', SHELL, '16 MiB')]), executable=LIVE, opens=1)
        self.assertEqual(status, 0)
        self.assertIs(report['ok'], True)
        self.assertEqual(report['idle_l40s'], [dict(minor=i, uuid=UUID, used_mib=64) for i in (1, 2)])
        self.assertEqual(set(report), set('kind ok host user time_ns data_parent parent_dev parent_ino free_bytes idle_l40s driver no_training_or_hold'.split()))

    def test_gpu_graphics_metadata_needs_no_process_inspection(self):
        missing = gpu(0, processes=[('G', None, '1 MiB'), ('G', 'N/A', '1 MiB')] * 24)
        invalid = gpu(1, processes=[('G', SHELL, '1 MiB')])
        invalid.find('.//pid').text = '/private/path'
        status, report = cli(missing, invalid, gpu(2, processes=[('G', SHELL, 'N/A')]))
        self.assertEqual(status, 1)
        rows = report['rejected_gpus']
        self.assertEqual([r['graphics_details'] for r in rows], [
            {'gpu_process_name_unknown': []}, {'gpu_pid_invalid': []}, {'gpu_process_memory_unknown': []}])
        self.assertTrue(all(r['reasons'] == ['graphics_unverified'] for r in rows))
        self.assertNotIn('/private/path', json.dumps(report))

    def test_verification_errors_and_owner_privacy(self):
        node = gpu(1, used='17 MiB', processes=[('G', SHELL, '16 MiB')])
        linked = NS(st_dev=2, st_ino=66, st_nlink=1)
        cases = [
            (PermissionError(), LIVE, NS(st_uid=123), 'proc_exe_permission_denied', 'gdm'),
            (PermissionError(), LIVE, NS(st_uid=124), 'proc_exe_permission_denied', 'other_user'),
            (PermissionError(), LIVE, PermissionError(), 'proc_exe_permission_denied', 'unknown'),
            (FileNotFoundError(), LIVE, FileNotFoundError(), 'proc_exe_unavailable', 'unknown'),
            (OSError('private-login'), LIVE, NS(st_uid=1000), 'proc_exe_io_error', 'own'),
            (linked, FileNotFoundError(), NS(st_uid=123), 'trusted_shell_unavailable', 'gdm'),
            (linked, LIVE, NS(st_uid=1000), 'live_inode_mismatch', 'own'),
        ]
        for exe, trusted, owner, reason, label in cases:
            with self.subTest(reason=reason, owner=label):
                status, report = cli(node, executable=exe, trusted=trusted, owner=owner,
                                     opens=1, owner_reads=1)
                self.assertEqual(status, 1)
                row, = report['rejected_gpus']
                self.assertEqual(row['reasons'], ['graphics_unverified'])
                self.assertEqual(row['graphics_details'], {reason: [label]})
                for private in ('7654321', '/proc', SHELL, 'private-login'):
                    self.assertNotIn(private, json.dumps(report))

    def test_deleted_build_checks_and_modeled_pinned_acceptance(self):
        node = gpu(1, used='17 MiB', processes=[('G', SHELL, '16 MiB')])
        deleted = dict(st_dev=2, st_ino=66, st_nlink=0, st_uid=0,
                       st_mode=stat.S_IFREG | 0o755, st_size=27264)
        valid_target = SHELL + ' (deleted)'
        cases = [
            ({'st_uid': 1000}, valid_target, 'deleted_metadata_mismatch'),
            ({}, '/private/path (deleted)', 'deleted_path_mismatch'),
            ({'st_size': 30000}, valid_target, 'deleted_pinned_size_mismatch'),
            ({}, valid_target, 'deleted_pinned_digest_mismatch'),
        ]
        for changed, target, reason in cases:
            with self.subTest(reason=reason):
                status, report = cli(node, executable=NS(**{**deleted, **changed}), target=target,
                                     owner=NS(st_uid=0), opens=1, owner_reads=1)
                self.assertEqual(status, 1)
                row, = report['rejected_gpus']
                self.assertEqual(row['reasons'], ['graphics_unverified'])
                self.assertEqual(row['graphics_details'], {reason: ['root']})
                self.assertNotIn('/private/path', json.dumps(report))
        status, report = cli(node, executable=NS(**deleted), pinned=True, opens=1)
        self.assertEqual(status, 0)
        self.assertEqual(report['idle_l40s'], [dict(minor=1, uuid=UUID, used_mib=17)])

    def test_nonmatching_and_bounded_inventory(self):
        others = [gpu(i, name='NVIDIA L40', uuid='ignored') for i in range(20)]
        status, report = cli(*others)
        self.assertEqual(status, 1)
        self.assertEqual(len(report['rejected_gpus']), 16)
        self.assertEqual(report['omitted_gpus'], 4)
        self.assertEqual(report['rejected_gpus'][0], dict(minor=0, name='NVIDIA L40', used_mib=64,
                                                         util_pct=0, reasons=['not_l40s']))
        _, mixed = cli(*others, gpu(20, util='1 %'))
        self.assertEqual(mixed['rejected_gpus'][0]['minor'], 20)
        self.assertEqual(mixed['omitted_gpus'], 5)
        _, empty = cli()
        self.assertEqual((empty['rejected_gpus'], empty['omitted_gpus']), ([], 0))

    def test_invalid_identity_and_mapping_still_abort_after_idle_device(self):
        self.assertEqual(cli(gpu(0), gpu(1, uuid='invalid')),
                         (1, {'ok': False, 'error': 'Invalid device identity'}))
        self.assertEqual(cli(gpu(0), device_major=42),
                         (1, {'ok': False, 'error': 'Invalid device mapping'}))


if __name__ == '__main__':
    unittest.main()
