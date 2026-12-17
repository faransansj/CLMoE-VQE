"""Snapshot terminal outcomes. Publish a matrix only after validating all stage receipts.

On Yonsei, verify checkpoint, compressed predictions and buffer bytes in place.
On the workstation, use receive.sh to retrieve the small signed-by-digest evidence
and export the exact populated matrix. No recalculation from paper aggregates.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(file):
    return json.loads(file.read_bytes())


def exclusive(path, obj):
    content = json.dumps(obj, indent=2, allow_nan=False)+'\n'
    if path.exists():
        need(path.read_text() == content, f'Conflicting previous export {path}')
    else:
        with path.open('x') as f:
            f.write(content)


def collect(root, dest=None, standard_only=False):
    ledger = [json.loads(s) for s in (root/'submissions.jsonl').read_text().splitlines()]
    statuses = []
    for run in (r for r in ledger if r['kind']=='train'):
        if standard_only and run['label'] != 'std':
            continue
        job, name = run['job'], run['name']
        d = root/'runs'/name
        if not (d/'complete.json').is_file():
            failure = load(d/'failure.json') if (d/'failure.json').is_file() else None
            statuses.append(dict(job=job, name=name, complete=False, failure=failure))
            continue
        doc = load(d/'complete.json'); setup = load(d/'setup.json'); cfg = doc['profile']; tasks = doc['tasks']
        need(doc['complete'] and doc['strict_reload'] and doc['job']==job and doc['method']==run['method'] and
             doc['dataset']==run['dataset'] and (doc['fold'] or 'std')==run['label'] and
             digest(d/'setup.json')==doc['setup_sha256'] and setup['profile']==cfg and cfg['scope']=='full' and
             cfg['epochs']==3 and cfg['train_topk']==cfg['valid_topk']==-1 and setup['initialization']['all_pretrained_tensors_preserved'], 'Failed setup gate: '+name)
        check = dict(run=name, job=job, complete_sha256=digest(d/'complete.json'), raw_verified=True)
        cert = root/('certificate-'+name+'.json')
        if dest is not None and not cert.exists():
            statuses.append(dict(job=job, name=name, complete=False, reason='awaiting raw certificate'))
            continue
        if dest is not None:
            need(load(cert)==check, 'Missing raw checkpoint/prediction certificate: '+name)
        for i,task in enumerate(tasks):
            path = d/f'stage-{i:02d}.json'; stage = load(path)
            need(stage['task']==task and digest(path)==doc['stage_sha256'][path.name], 'Bad stage receipt')
            if dest is None:
                ck = d/stage['checkpoint']; need(ck.stat().st_size==stage['checkpoint_bytes'] and digest(ck)==stage['checkpoint_sha256'], 'Bad weights')
                need(digest(d/f'test-{i:02d}.jsonl.gz')==stage['trace_sha256'], 'Bad predictions')
                if stage['replay']['count']:
                    need(digest(d/f'replay-{i:02d}.json')==stage['replay']['sha256'], 'Bad replay buffer')
            for subset,matrix in doc['matrices'].items():
                need(list(matrix)==tasks and list(matrix[task])==tasks[0 if subset=='all' else 1:i+1] and
                     matrix[task]==stage['cells'][subset] and all(math.isfinite(v) and 0<=v<=100 for v in matrix[task].values()), 'Bad triangle')
        if dest is None:
            exclusive(cert,check)
        else:
            for subset,matrix in doc['matrices'].items():
                exclusive(dest/f'{name}-{subset}.json', dict(dataset=doc['dataset'], method=doc['method'], tasks=tasks, matrix=matrix,
                    subset=subset, fold=doc['fold'], seed=doc['seed'], provenance=dict(source=str((d/'complete.json').relative_to(dest.parents[3])),
                    sha256=check['complete_sha256'], job=job, backbone_sha256=setup['initialization']['backbone_sha256'],
                    initial_state_sha256=setup['initialization']['model_state_sha256_before_training'], raw_certificate=str(cert.relative_to(dest.parents[3])),
                    note='Controlled Protocol A port; native full-weight optimization and dropout vs frozen Ours; ER separately updates on replay.')))
        statuses.append(dict(job=job,name=name,complete=True, certificate=cert.name))
    if dest is None:
        ids = ','.join(row['job'] for row in statuses)
        accounting = subprocess.run(['sacct','-n','-X','-P','-j',ids,'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True,capture_output=True)
        report = dict(statuses=statuses, accounting=accounting.stdout if accounting.returncode==0 else None,
                      accounting_error=accounting.stderr if accounting.returncode else None)
        exclusive(root/('terminal-'+__import__('os').environ['SLURM_JOB_ID']+'.json'),report)
    print('CERTIFIED_BASELINE_RUNS', sum(r['complete'] for r in statuses), 'of', len(statuses))


if __name__=='__main__':
    root = Path(sys.argv[1]).resolve()
    standard_only = sys.argv[2:] == ['--standard-only']
    collect(root, Path(sys.argv[2]).resolve() if len(sys.argv)>2 and not standard_only else None, standard_only)
