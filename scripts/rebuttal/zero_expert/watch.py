"""Operator-run: one SSH login waits for the published summary and streams only result files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile

from scoring import FOLDS, aggregate

ROOT = Path(__file__).resolve().parents[3] / 'results/rebuttal_experiments/zero_expert'
PARTS = tuple(f'results/{b}/{f}' for b in ('qv', 'qvo') for f in FOLDS)
FILES = ['summary.json', 'SHA256SUMS', 'launch.py', 'worker.py', 'model.py', 'scoring.py'] + [
    name for part in PARTS for name in (part + '.log', *(f'{part}/{n}' for n in
    ('report.json', 'lock.json', 'val-samples.jsonl.gz', 'test-samples.jsonl.gz')))]


def remote(directory):
    return f'''set -eu
cd {shlex.quote(str(directory))}
last=-1
for ((i=0; i<4320; i++)); do
  if [[ -s summary.json ]]; then exec tar -cf - -- {shlex.join(FILES)}; fi
  if [[ -e batch.failed ]]; then tail -n 60 batch.log >&2; exit 1; fi
  count=0
  for part in {shlex.join(PARTS)}; do
    if [[ -s "$part/report.json" ]]; then ((++count));
    elif [[ -f "$part.log" ]] && tail -n 80 "$part.log" | grep -Eq 'ChildFailedError|torch.distributed.elastic.multiprocessing.errors.ChildFailedError'; then
      echo "FAILED: $part" >&2; tail -n 80 "$part.log" >&2; exit 1
    fi
  done
  if [[ $last != "$count" ]]; then echo "Completed: $count/10" >&2; last=$count; fi
  sleep 60
done
echo 'No published summary within 72 hours' >&2; exit 1'''


def collect(stream, tmp):
    received = {}
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for item in archive:
            if not item.isfile() or item.name not in FILES or item.name in received:
                raise ValueError('Unexpected archive member: ' + item.name)
            dest = tmp / item.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.extractfile(item) as src, dest.open('xb') as out:
                for block in iter(lambda: src.read(1 << 20), b''):
                    digest.update(block); out.write(block)
            received[item.name] = digest.hexdigest()
    if set(received) != set(FILES):
        raise ValueError('Incomplete archive')
    for part in PARTS:
        fold = tmp / part
        report = json.loads((fold / 'report.json').read_text()); lock = json.loads((fold / 'lock.json').read_text())
        for name, expected in [('lock.json', report['validation_lock_sha256']),
                               ('test-samples.jsonl.gz', report['test_samples_sha256']),
                               ('val-samples.jsonl.gz', lock['val_samples_sha256'])]:
            if received[f'{part}/{name}'] != expected:
                raise ValueError(f'Digest mismatch: {part}/{name}')
    if aggregate(tmp / 'results') != json.loads((tmp / 'summary.json').read_text()):
        raise ValueError('Recomputed ten-fold report disagrees with published summary')


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('attempt'); a = ap.parse_args()
    if not re.fullmatch(r'zero-\d{8}T\d{6}Z', a.attempt):
        ap.error('invalid attempt ID')
    os.umask(0o077); ROOT.mkdir(parents=True, exist_ok=True); dest = ROOT / a.attempt
    if dest.exists():
        raise FileExistsError(dest)
    tmp = Path(tempfile.mkdtemp(prefix='.' + a.attempt + '-', dir=ROOT))
    print('Watching', a.attempt, 'local receive directory:', tmp, flush=True)
    cmd = ['ssh', '-T', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', '-o', 'ClearAllForwardings=yes',
           '-o', 'ControlPath=none', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=4',
           'user@165.132.172.62', 'bash -c ' + shlex.quote(remote(Path('/data/midori') / a.attempt))]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        if not proc.stdout.peek(1):
            status = proc.wait()
            sys.exit(f'No result archive received (remote exit {status}); see SSH/worker log above. Not publishing.')
        try:
            collect(proc.stdout, tmp)
            # Drain tar record padding before checking the SSH exit status.
            while proc.stdout.read(65536):
                pass
        except BaseException:
            proc.stdout.close(); proc.terminate(); raise
        if proc.wait():
            sys.exit('SSH/transfer failed; not publishing')
    tmp.rename(dest); print('Verified and collected:', dest / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
