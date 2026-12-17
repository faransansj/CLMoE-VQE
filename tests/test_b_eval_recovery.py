"""Consumer-visible durability on interrupted/ambiguous scheduler admission."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/yonsei_dc1/ours'))
from prepare_b_eval_recovery import submit_jobs


@pytest.mark.parametrize('failure', ['rejected', 'ambiguous', 'interrupted'])
def test_stops_admission_without_losing_an_already_accepted_job(tmp_path, monkeypatch, failure):
    manifest_path = tmp_path / 'campaign.json'
    manifest = {
        'execution_complete': False,
        'admission': {'accepted_job_ids': [], 'accepted_jobs': 0, 'complete': False},
        'jobs': [
            {'id': 'first', 'sbatch': '/first.sbatch', 'dependencies': [], 'dependency_type': 'afterok'},
            {'id': 'second', 'sbatch': '/second.sbatch', 'dependencies': ['first'], 'dependency_type': 'afterok'},
            {'id': 'third', 'sbatch': '/third.sbatch', 'dependencies': ['second'], 'dependency_type': 'afterok'},
        ],
    }
    calls = []

    def scheduler(argv, *, stdout, stderr):
        calls.append(argv)
        if len(calls) == 1:
            stdout.write(b'12345;cluster\n')
            return subprocess.CompletedProcess(argv, 0)
        # The first accepted job must be recoverable before another admission.
        durable = json.loads(manifest_path.read_text())
        assert durable['admission']['accepted_job_ids'] == ['12345']
        receipts = [json.loads(line) for line in (tmp_path / 'submission-ledger.jsonl').read_text().splitlines()]
        assert receipts[-2]['event'] == 'receipt' and receipts[-2]['job_id'] == '12345'
        assert (tmp_path / 'receipts/000000.stdout').read_bytes() == b'12345;cluster\n'
        assert '--dependency=afterok:12345' in argv
        if failure == 'rejected':
            stderr.write(b'QOSMaxSubmitJobPerUserLimit\n')
            return subprocess.CompletedProcess(argv, 1)
        stdout.write(b'accepted receipt was interrupted\n')
        if failure == 'interrupted':
            raise KeyboardInterrupt('simulated interruption after scheduler bytes')
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr('prepare_b_eval_recovery.subprocess.run', scheduler)
    expected = KeyboardInterrupt if failure == 'interrupted' else ValueError
    with pytest.raises(expected):
        submit_jobs(manifest, manifest_path, tmp_path)
    durable = json.loads(manifest_path.read_text())
    assert len(calls) == 2  # Never admit downstream work after an uncertain receipt.
    assert durable['admission']['accepted_job_ids'] == ['12345']
    assert durable['admission']['accepted_jobs'] == 1
    assert not durable['admission']['complete'] and not durable['execution_complete']
    assert 'error' in durable['admission']
    assert durable['jobs'][0]['submission']['job_id'] == '12345'
    assert 'submission' not in durable['jobs'][2]
    if failure != 'interrupted':
        assert durable['jobs'][1]['submission']['state'] == ('failed' if failure == 'rejected' else 'unknown')
    else:
        assert (tmp_path / 'receipts/000001.stdout').read_bytes() == b'accepted receipt was interrupted\n'
