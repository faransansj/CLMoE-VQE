import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "yonsei_dc1"))
import watch_scot_progress


class WatchScotProgressTests(unittest.TestCase):
    def test_byte_stderr_keeps_failed_observation_json_serializable(self):
        error = subprocess.CalledProcessError(
            255, ["ssh", "Yonsei-DC1"], stderr=b"Connection timed out\n"
        )
        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            watch_scot_progress.subprocess, "run", side_effect=error
        ):
            report = watch_scot_progress.observe(
                SimpleNamespace(
                    interval=10800,
                    control_socket=None,
                    host="Yonsei-DC1",
                    output=Path(output_dir),
                ),
                jobs=[],
                previous={},
                verdicts=[],
            )

        self.assertEqual(report["status"], "observation_failed")
        self.assertEqual(report["detail"], "Connection timed out\n")
        self.assertEqual(report["alerts"][0]["kind"], "monitoring_unavailable")
        self.assertEqual(json.loads(json.dumps(report)), report)


if __name__ == "__main__":
    unittest.main()
