#!/usr/bin/env python3
"""Receive only small exhibit job evidence. Never train, submit, or touch the baseline campaign."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess

PAPER = Path(__file__).resolve().parents[1]
ARTIFACTS = PAPER.parents[1] / 'artifacts/yonsei-dc1'
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=15 -S none'
HOST = 'Yonsei-DC2'
SCRATCH = '/scratch2/faransansj'
WARM = ARTIFACTS / 'warm-eval-20261124'
ORDER = ARTIFACTS / 'order-20261124'
STATUS = PAPER / 'configs/exhibit_campaign_status.json'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'OUT_OF_MEMORY',
            'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}
WARM_FILTER = ('*/', 'evaluation-summary.json', 'provenance.json', '*.log')
ORDER_FILTER = ('*/', '/submissions.jsonl', '/a/summary-*.json', '/warm/summary-*.json',
                '/warm/preparation.json', '/factorial/source-pins.json', '/factorial/pairs/*.json',
                '/factorial/attempts/full02/*/*/bank.json', '/calib/banks/*/*/calib.json', '/logs/*.log')


def remote(command):
    return subprocess.check_output([*shlex.split(SSH), HOST, command], text=True)


def receive(dest, source, includes):
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-rltm', '-e', SSH, *(f'--include={p}' for p in includes), '--exclude=*',
                    f'{HOST}:{SCRATCH}/{source}/', str(dest) + '/'], check=True)


def load(path):
    return json.loads(path.read_text())


def ledger(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def observe(ids, previous):
    if not all(re.fullmatch(r'[0-9]+', j) for j in ids):
        raise ValueError('Invalid Slurm job ID in submission ledger')
    queue = remote('squeue -u "$USER" -h -o "%i|%T|%R"')
    live = {}
    for line in queue.splitlines():
        jid, state, reason = line.split('|', 2)
        if jid in ids:
            live[jid] = dict(state=state, reason=reason, evidence='squeue')
    jobs = {j: row for j, row in previous.items() if j in ids and row['state'] in TERMINAL}
    jobs.update(live)
    unknown = sorted(ids - jobs.keys())
    if unknown:
        result = remote('for j in ' + ' '.join(unknown) + '; do scontrol -o show job "$j" 2>/dev/null || true; done')
        for line in result.splitlines():
            fields = dict(token.split('=', 1) for token in line.split() if '=' in token)
            if fields.get('JobId') in unknown:
                jobs[fields['JobId']] = dict(state=fields['JobState'], reason=fields.get('Reason', ''),
                                            exit_code=fields.get('ExitCode'), evidence='scontrol')
    return {j: jobs.get(j, dict(state='UNKNOWN', reason='No retained scheduler state', evidence='submission'))
            for j in sorted(ids)}


def main():
    receive(WARM, 'ours-warm-eval-20261124', WARM_FILTER)
    receive(ORDER, 'ours-order-20261124', ORDER_FILTER)
    warm = ledger(PAPER / 'logs/warm_eval_submissions.jsonl')
    order = ledger(ORDER / 'submissions.jsonl')
    ids = {str(row['job']) for row in (*warm, *order)} | {'2863314'}
    if len(ids) != 41 or len(warm) != 16 or len(order) != 24:
        raise ValueError('Incomplete or duplicate exhibit submission receipts')
    prior = load(STATUS)['jobs'] if STATUS.is_file() else {}
    jobs = observe(ids, prior)
    stamp = datetime.now(timezone.utc).isoformat()
    tmp = STATUS.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(observed_at=stamp, jobs=jobs), indent=2) + '\n')
    tmp.replace(STATUS)
    print('EXHIBIT_CAMPAIGN_RECEIVED', stamp, dict(Counter(r['state'] for r in jobs.values())))


if __name__ == '__main__':
    main()
