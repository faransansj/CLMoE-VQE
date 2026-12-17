"""Recover the six observed node24 CUDA-init failures and their never-started descendants only."""
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path('/scratch2/faransansj/ours-improvements-20261120/a')
FAILED = {'2831437', '2831440', '2831455', '2831461', '2831467', '2831473'}
KEEP = {'A-NQA-STD', 'A-NQA-COMP-G0'}


def main():
    manifest = json.loads((ROOT / 'submissions.json').read_text())
    if not all(json.loads((ROOT / f).read_text())['ok'] is True for f in ('preparation.json', 'nextqa-preflight.json')):
        raise RuntimeError('Invalid prior gates')
    old = {j['id']: j for j in manifest['jobs']}
    active = set(subprocess.check_output(['squeue', '-u', 'faransansj', '-h', '-o', '%i'], text=True).split())
    archive = ROOT / 'failed-node24'
    archive.mkdir()
    failures = {}
    for id in sorted(FAILED):
        job = old[id]; name = job['stream']; run = ROOT / 'runs' / name
        log = ROOT / 'logs' / f'wA-train-{name}-{id}.log'
        text = log.read_text()
        state = subprocess.check_output(['scontrol', 'show', 'job', '-o', id], text=True)
        if (id in active or 'JobState=FAILED' not in state or 'NodeList=node24' not in state or 'CUDA unknown error' not in text or 'exactly one BF16-capable allocated GPU' not in text or list((run / 'snap').iterdir())):
            raise RuntimeError('Not a documented premodule allocation failure: ' + id)
        failures[id] = {'stream': name, 'log': str(log), 'log_sha256': hashlib.sha256(log.read_bytes()).hexdigest(), 'controller': state.strip()}
    for id, failure in failures.items():
        (ROOT / 'runs' / failure['stream']).rename(archive / id)
    archive.joinpath('failures.json').write_text(json.dumps(failures, indent=2) + '\n')
    mapping = {}; updated = []
    with (ROOT / 'submission-ledger-node24.jsonl').open('x', buffering=1) as ledger:
        for job in manifest['jobs']:
            id = job['id']; name = job['stream']; step = job['step']
            if name in KEEP or step in ('prepare', 'preflight'):
                updated.append(job); continue
            if id in active or (step != 'train' and list((ROOT / 'logs').glob(f'*-{id}.log'))):
                raise RuntimeError('Original job not absent or job already executed: ' + id)
            dependency = mapping.get(job['afterok'], job['afterok'])
            cmd = [('--exclude=node[05,24]' if v == '--exclude=node05' else '--dependency=afterok:' + dependency if v.startswith('--dependency=') else v) for v in job['argv']]
            new = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not new.isdigit():
                raise RuntimeError('Invalid Slurm receipt: ' + new)
            record = {**job, 'id': new, 'afterok': dependency, 'argv': cmd, 'supersedes': id}; mapping[id] = new
            updated.append(record); ledger.write(json.dumps(record) + '\n'); print(new, name, step, flush=True)
    for stream in manifest['streams'].values():
        for key in ('train_job', 'reload_job', 'summary_job', 'gate'):
            stream[key] = mapping.get(stream[key], stream[key])
    manifest.update(jobs=updated, allocation_recovery={'failed_node24': sorted(FAILED), 'kept': sorted(KEEP), 'superseded_ids': mapping, 'failed_evidence': str(archive / 'failures.json')})
    with (ROOT / 'submissions-node24.json').open('x') as handle:
        json.dump(manifest, handle, indent=2); handle.write('\n')


if __name__ == '__main__':
    main()
