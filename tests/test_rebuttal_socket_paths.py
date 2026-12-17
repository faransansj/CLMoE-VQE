"""Exercise the actual fold temp lifetime with Linux multiprocessing's generated listener path."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class FoldSockets(unittest.TestCase):
    def test_long_attempt_can_open_multiprocessing_socket(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts/rebuttal'
        with tempfile.TemporaryDirectory(dir='/tmp') as base:
            assets = Path(base) / 'donor/payload'
            out = Path(base) / 'results' / ('x' * 80)
            out.mkdir(parents=True)
            for name in ('warm_comp', 'visual_freeze'):
                spec = importlib.util.spec_from_file_location(name, scripts / name / 'run.py')
                run = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(run)
                used = []

                def bind(*args):
                    tmp = Path(args[-1]); used.append(tmp)
                    self.assertEqual(tmp.stat().st_mode & 0o777, 0o700)
                    subprocess.run([sys.executable, '-c',
                                    'from multiprocessing.connection import Listener; import os; '
                                    's=Listener(family="AF_UNIX"); '
                                    'assert s.address.startswith(os.environ["TMPDIR"] + "/"); s.close()'],
                                   env=dict(os.environ, TMPDIR=str(tmp)), cwd=out, check=True)

                with self.subTest(name=name), patch.object(run, '_run_fold', bind), patch.object(run, 'SEALED', assets):
                    if name == 'warm_comp':
                        run.run_fold(None, assets, out, 'G0', {})
                    else:
                        run.run_fold(out, 'G0', 'uuid', ())
                    self.assertFalse(used[0].exists())
