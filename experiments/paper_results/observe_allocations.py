"""Capture retained Slurm parent job records without submitting or changing any job.

Run on the workstation: python3 -B observe_allocations.py SUBMISSIONS.jsonl OUTPUT.jsonl
One squeue snapshot per minute; scontrol only on state changes or queue disappearance.
The immutable JSONL is usable during observation. Expired records are not estimates.
"""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-S', 'none', 'Yonsei-DC2']
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE'}


def remote(command):
    return subprocess.run([*SSH, command], capture_output=True, text=True, timeout=50)


def observe(ledger, output):
    jobs = {str(r['job']) for r in map(json.loads, ledger.read_text().splitlines()) if r['kind'] == 'train'}
    if not jobs or not all(j.isdecimal() for j in jobs):
        raise ValueError('No numeric training jobs in ledger')
    previous = {}
    deadline = time.monotonic() + 48 * 3600
    with output.open('x', buffering=1) as log:
        def record(**event):
            print(json.dumps({'utc': dt.datetime.now(dt.timezone.utc).isoformat(), **event}), file=log)
        record(ledger=str(ledger), jobs=sorted(jobs), interval_s=60, deadline_h=48)
        while jobs and time.monotonic() < deadline:
            try:
                q = remote('squeue -h -u "$USER" -t all -o "%A %T"')
                if q.returncode:
                    raise RuntimeError(q.stderr)
                snapshot = dict(s.split() for s in q.stdout.splitlines() if s.strip())
                changes = [j for j in sorted(jobs) if previous.get(j) != snapshot.get(j, 'ABSENT')]
                if changes:
                    # Keep stderr from scontrol tied to its job; an invalid ID cannot attest success.
                    cmd = 'for id in ' + shlex.join(changes) + '; do echo "# $id"; scontrol show job -o "$id" 2>&1; done; true'
                    response = remote(cmd)
                    if response.returncode:
                        raise RuntimeError(response.stderr)
                    for group in response.stdout.split('# ')[1:]:
                        job, _, text = group.strip().partition('\n')
                        if job not in changes:
                            raise ValueError('Unexpected scheduler response: ' + group)
                        fields = dict(t.split('=', 1) for t in text.split() if '=' in t)
                        record(job=job, queue=snapshot.get(job, 'ABSENT'), scontrol=text)
                        if fields.get('JobId') == job:
                            previous[job] = fields.get('JobState')
                            if previous[job] in TERMINAL:
                                jobs.remove(job)
                        elif 'Invalid job id specified' in text and job not in snapshot:
                            jobs.remove(job)
            except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
                record(query_error=str(exc))
            if jobs:
                time.sleep(60)
        record(finished=True, still_unresolved_at_deadline=sorted(jobs))


if __name__ == '__main__':
    observe(*(Path(arg) for arg in sys.argv[1:]))
