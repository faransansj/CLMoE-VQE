"""Retrieve newly completed A artifacts; never overwrite acquired evidence or resubmit jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


DEST = Path('artifacts/yonsei-dc1/improvements-20261120/a')
SSH = ['ssh', '-o', 'BatchMode=yes', 'Yonsei-DC2']


def ssh(command):
    return subprocess.check_output([*SSH, command])


def fetch(root, relative, digest=None):
    dst = DEST / relative
    if dst.exists():
        if digest and hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError('Existing local evidence differs: ' + str(dst))
        return
    data = ssh('cat -- ' + shlex.quote(str(root / relative)))
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Transferred evidence differs: ' + str(relative))
    if dst.suffix == '.json':
        json.loads(data)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('xb') as handle:
        handle.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--manifest', type=Path, default=DEST / 'submissions-node24.json')
    args = parser.parse_args()
    ledger = json.loads(args.manifest.read_text())
    root = Path(ledger['root'])
    receipts = {ledger['prepare']: 'preparation.json', ledger['nextqa_preflight']: 'nextqa-preflight.json', **{s['summary_job']: s['summary'] for s in ledger['streams'].values()}}
    jobs = {j['id']: j for j in ledger['jobs']}
    finished = set()
    while True:
        # Prefer immutable artifacts over accounting (which can be unavailable).
        remote = ssh(f'cd {shlex.quote(str(root))} && find . -maxdepth 1 -type f -size +0c -printf "%f\\n" && echo === && squeue -h -u "$USER" -o "%i|%T|%j" | grep "|wA-" || :').decode()
        files, lines = remote.split('===\n')
        present = set(files.splitlines())
        active = {line.split('|', 1)[0] for line in lines.splitlines()}
        for jobid, artifact in receipts.items():
            if jobid in finished or artifact not in present or jobid in active:
                continue
            fetch(root, artifact)
            row = json.loads((DEST / artifact).read_text())
            if row['ok'] is not True:
                raise RuntimeError('Failed ' + artifact)
            for proof in row.get('pairing', {}).get('stage_proofs', []):
                fetch(root, Path(proof['proof']).relative_to(root), proof['proof_sha256'])
            finished.add(jobid)
            print('RECEIVED', jobid, artifact, flush=True)
        if len(finished) == len(receipts):
            return
        lost = [j for j in receipts if j not in finished and j not in active and receipts[j] not in present]
        if lost:
            # Fetch scheduler error tails from this campaign only, not unrelated jobs.
            unfinished = [j for j in jobs if j not in active]
            for jobid in unfinished:
                j = jobs[jobid]
                path = 'logs/wA-' + j['step'] + '-' + j['stream'] + '-' + jobid + '.log'
                details = ssh(f'test ! -f {shlex.quote(str(root / path))} || tail -c 4000 {shlex.quote(str(root / path))} | tail -n 15').decode(errors='replace')
                if 'Error' in details or 'Traceback' in details or 'failed' in details.lower():
                    print('FAILURE', jobid, details, flush=True)
            raise RuntimeError('Terminal or absent jobs with missing artifacts: ' + repr(lost))
        if not args.follow:
            return
        time.sleep(75)


if __name__ == '__main__':
    main()
