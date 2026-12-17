"""Export only this terminal run's scientific artifacts; verify the received stream before publishing results."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile

TERMINAL = ('PASSED', 'FAILED', 'INTERRUPTED')
TOP = {'primary.json', 'comparison.json', 'summary-A-VQA-STD.json', 'first-optimizer-step.json', 'phase-events.jsonl'}
REQUIRED = {'run/primary.json', 'run/comparison.json', 'run/summary-A-VQA-STD.json',
            'run/first-optimizer-step.json', 'run/calibration/calibrated.json', 'run/calibration/validation-selection.json',
            'run/runs/A-VQA-STD/provenance.json', 'run/runs/A-VQA-STD-reload/reload.json'}


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def allowed(name):
    p = PurePosixPath(name)
    if str(p) != name or p.is_absolute() or '..' in p.parts:
        return False
    s = p.parts
    if len(s) == 2 and s[0] == 'run':
        return s[1] in TOP or p.suffix in ('.log', '.json', '.jsonl')
    if len(s) == 3 and s[:2] in (('run', 'calibration'), ('run', 'logs')):
        return p.suffix in ('.json', '.jsonl', '.gz', '.log')
    if len(s) in (4, 5) and s[:2] == ('run', 'runs') and s[2] in ('A-VQA-STD', 'A-VQA-STD-reload'):
        return (len(s) == 4 or s[3] == 'snap') and p.suffix in ('.pth', '.json', '.jsonl', '.log')
    return False


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.h = hashlib.sha256()

    def read(self, n):
        data = self.stream.read(n)
        self.h.update(data)
        return data


def data_member(tf, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o600
    tf.addfile(info, io.BytesIO(data))


def export():
    work = Path('/data/midori/ours-vqa-rank16-66666-v1')
    ensure(Path.cwd() == work and Path(__file__).resolve().parent == work/'bundle', 'unexpected campaign')
    st = json.loads(subprocess.check_output(['/usr/bin/python3', '-IB', str(work/'bundle/remote.py'), 'status']))
    ensure(st['state'] in TERMINAL and not any(st.get(k) for k in ('worker_alive', 'supervisor_alive', 'session_alive')),
           'fetch requires a terminal run with no live worker; use status')
    seal = json.loads((work/'sealed.json').read_text())
    entries = {}
    # List specific output directories, not a recursive copy of caches, sources, or shared data links.
    candidates = sorted({p for glob in ('run/*', 'run/logs/*', 'run/calibration/*', 'run/runs/A-VQA-STD/*',
                                          'run/runs/A-VQA-STD/snap/*', 'run/runs/A-VQA-STD-reload/*') for p in work.glob(glob)
                         if allowed(p.relative_to(work).as_posix())})
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as tf:
        for p in candidates:
            s = p.lstat()
            ensure(stat.S_ISREG(s.st_mode) and p.resolve(strict=True) == p and s.st_uid == os.getuid(), 'unexpected export path: ' + str(p))
            name = p.relative_to(work).as_posix()
            info = tarfile.TarInfo(name)
            info.size, info.mode = s.st_size, 0o600
            with p.open('rb') as f:
                reader = DigestReader(f)
                tf.addfile(info, reader)
            entries[name] = reader.h.hexdigest()
        if st['state'] == 'PASSED':
            ensure(REQUIRED <= entries.keys(), 'passed status without required scientific artifacts')
        data_member(tf, 'handoff.json', json.dumps(dict(status=st, seal=seal, files=entries), sort_keys=True).encode())


def inspect_archive(path, local_seal):
    entries = {}
    handoff = comparison = summary = None
    with tarfile.open(path, mode='r|') as tf:
        for m in tf:
            ensure(handoff is None and m.isreg() and not m.issparse() and (allowed(m.name) or m.name == 'handoff.json')
                   and m.name not in entries, 'unexpected or repeated result member: ' + m.name)
            with tf.extractfile(m) as f:
                if m.name in ('handoff.json', 'run/comparison.json', 'run/summary-A-VQA-STD.json'):
                    ensure(m.size < 4 * 2**20, 'oversized result metadata')
                    raw = f.read()
                    if m.name == 'handoff.json':
                        handoff = json.loads(raw)
                        continue
                    if m.name == 'run/comparison.json':
                        comparison = json.loads(raw)
                    else:
                        summary = json.loads(raw)
                    entries[m.name] = hashlib.sha256(raw).hexdigest()
                else:
                    reader = DigestReader(f)
                    while reader.read(1 << 20):
                        pass
                    entries[m.name] = reader.h.hexdigest()
    ensure(handoff and handoff['seal'] == local_seal and handoff['files'] == entries,
           'missing terminal receipt, different release, or mismatched file fingerprints')
    state = handoff['status']['state']
    ensure(state in TERMINAL, 'result is not terminal')
    if state == 'PASSED':
        ensure(REQUIRED <= entries.keys() and comparison and comparison.get('complete') is True,
               'no complete scientific comparison')
        status = handoff['status']
        ensure(status['exit_code'] == 0 and status['optimizer_step_confirmed'] is True
               and not any(status.get(k) for k in ('worker_alive', 'supervisor_alive', 'session_alive')),
               'nonterminal process or missing optimizer evidence')
        names = {'summary': 'run/summary-A-VQA-STD.json', 'primary': 'run/primary.json',
                 'comparison': 'run/comparison.json', 'selection': 'run/calibration/validation-selection.json',
                 'calibrated': 'run/calibration/calibrated.json'}
        ensure(status['validation']['sha256'] == {k: entries[n] for k, n in names.items()},
               'outputs changed between completion and collection')
        native, = summary['runs']
        ensure(summary['ok'] and native['reload_exact'] and native['frozen_experts_unchanged']
               and native['provenance_sha256'] == entries['run/runs/A-VQA-STD/provenance.json'],
               'native provenance differs from strict summary')
        work = PurePosixPath('/data/midori/ours-vqa-rank16-66666-v1')
        pinned = {str(PurePosixPath(x['path']).relative_to(work)): x['sha256'] for x in native['checkpoint_hashes']}
        ensure(len(pinned) == 11 and pinned == {k: v for k, v in entries.items() if k.endswith('.pth')},
               'checkpoint handback incomplete or changed')
    return {'state': state, 'verified_files': len(entries), 'comparison': comparison if state == 'PASSED' else None,
            'seal': local_seal, 'status': handoff['status']}


if __name__ == '__main__':
    export()
