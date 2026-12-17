"""Run on the workstation in the operator's own terminal. start stages and dispatches once; status/fetch never dispatch."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

from export_run import inspect_archive
from transfer import CAMPAIGN, file_sha, put_json, require, verify

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[2] / 'artifacts'
ART = ARTIFACTS / 'sclab3/vqa-rank16-20261201'
YONSEI = ARTIFACTS / 'yonsei-dc1/vqa-rank16-20261201'
SSH = ['ssh', '-F', '/dev/null', '-T', '-x', '-a', '-o', 'StrictHostKeyChecking=yes', '-o', 'ControlPath=none',
       '-o', 'ClearAllForwardings=yes', '-o', 'PubkeyAuthentication=no', '-o', 'PreferredAuthentications=keyboard-interactive,password',
       '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=4', 'user@165.132.172.62']


def retired():
    record = json.loads((YONSEI/'migrated-to-sclab3.json').read_text())
    require(record.get('campaign') == 'vqa-rank16-20261201' and record.get('destination') == 'SCLAB3',
            'no verified campaign cutover')
    state = subprocess.run(['systemctl', '--user', 'show', 'clmoe-vqa-rank16-admit-20261201.service',
                            '-p', 'ActiveState', '--value'], text=True, stdout=subprocess.PIPE)
    require(state.returncode in (0, 4) and state.stdout.strip() in ('inactive', 'failed'),
            'Yonsei admission state is active or unknown; refuse SCLAB3 dispatch')
    with (YONSEI/'admit.lock').open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any(os.path.lexists(YONSEI/n) for n in ('admission-claimed','admission-host.txt','submission.log','native-jobs.tsv','remote-root.txt')),
                'Yonsei has a submission attempt; reconcile it before launching elsewhere')


def invocation(action, header):
    # The bootstrap itself travels over the verified connection, not a mutable remote checkout.
    text = (ART/'bundle/transfer.py').read_text() + '\ntry:\n    main(' + repr(action) + ', ' + repr(header) + ")\nexcept (OSError,ValueError,subprocess.SubprocessError) as e:\n    sys.exit(str(e))\n"
    return [*SSH, shlex.join(['/usr/bin/python3', '-IB', '-c', text])]


def start_or_status(action, argv, header, directory):
    archive = ART/f'launch-{header["manifest_sha256"]}.tar.gz'
    if action == 'start':
        require(archive.stat().st_size == header['size_bytes'] and file_sha(archive) == header['archive_sha256'],
                'local launch package differs from verified release')
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    logpath = directory/f'{timestamp}-{action}.log'
    with logpath.open('xb') as log, subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            if action == 'start':
                line = proc.stdout.readline()
                log.write(line)
                if line == b'SEND_PACKAGE\n':
                    print(f'Staging {header["size_bytes"]:,} bytes of code and controls; COCO features and the base model stay in place.', flush=True)
                    with archive.open('rb') as src:
                        shutil.copyfileobj(src, proc.stdin, 1 << 20)
                elif line == b'REUSE_PACKAGE\n':
                    print('Using existing sealed package. No previous run is overwritten or restarted.', flush=True)
                else:
                    if line:
                        sys.stdout.buffer.write(line)
                    raise ValueError('remote staging refused before dispatch; see SSH output and ' + str(logpath))
            proc.stdin.close()
            for line in proc.stdout:
                sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
                log.write(line); log.flush()
            rc = proc.wait()
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
    print('Operator receipt:', logpath, file=sys.stderr)
    return rc


def fetch(argv, header):
    final = ART/'results.tar'
    if final.exists():
        report = inspect_archive(final, header)
    else:
        with tempfile.NamedTemporaryFile(dir=ART, prefix='received-', suffix='.unverified.tar', delete=False) as tmp:
            path = Path(tmp.name)
            rc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=tmp).returncode
        if not path.stat().st_size:
            path.unlink()
            raise ValueError('no result received (exit ' + str(rc) + '); use status')
        require(rc == 0, 'incomplete transfer retained: ' + str(path))
        print('Checking received member hashes; original archive retained on failure:', path, file=sys.stderr)
        report = inspect_archive(path, header)
        os.link(path, final)
        path.unlink()
    if not (ART/'results.json').exists():
        put_json(ART/'results.json', report)
    print(json.dumps(report, indent=2))
    return 0 if report['state'] == 'PASSED' else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('start','status','fetch'))
    action = ap.parse_args().action
    require(sys.stdin.isatty(), 'Run in your own local terminal; do not pipe SSH credentials.')
    header = json.loads((ART/'release.json').read_text())
    require(header['campaign'] == CAMPAIGN, 'wrong local release')
    verify(ART/'bundle', header)
    if action == 'start':
        retired()
    directory = ART/'operator-events'
    directory.mkdir(exist_ok=True, mode=0o700)
    argv = invocation(action, header)
    return fetch(argv, header) if action == 'fetch' else start_or_status(action, argv, header, directory)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
