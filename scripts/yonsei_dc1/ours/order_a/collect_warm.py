"""Certify one reverse-order warm run against its independently summarized cold control."""
import argparse
import json
import os
from pathlib import Path

import torch

from prepare import COLD, WARM
from previous_qv import tensor_digest
from ours_protocol import authenticate_readiness, ours_config, ours_flags, require, sha256
from run_ours_vlt5 import dump
from scot_protocol import ids_digest
from summarize_ours_vlt5 import validate_run


DATASETS = {'A-VQA-STD': 'vqav2', 'A-NQA-STD': 'nextqa'}


def load(path):
    return json.loads(path.read_text())


def checked_json(path, expected):
    require(sha256(path) == expected, 'Changed evidence: ' + str(path))
    return load(path)


def stage_proof(run, idx, task, provenance, previous):
    path = run / 'snap' / f'warm_init_{idx:02d}.json'
    digest = provenance['json_artifacts_sha256'][path.name]
    row = checked_json(path, digest)
    require(row['stage'] == idx and row['source_stage'] == (idx - 1 if idx else None)
            and row['older_frozen'] is True and row['independent_storage'] is bool(idx),
            'Invalid warm initialization event: ' + str(path))
    checkpoint = run / 'snap' / f'ours_stage_{idx:02d}_{task}.pth'
    projections = torch.load(checkpoint, map_location='cpu')['bank']['projections']
    require(set(row['targets']) == set(projections) and len(projections) == 72, 'Missing Q/V target')
    trained = {}
    changed = 0
    for target, projection in projections.items():
        factors = row['targets'][target]
        require(set(factors) == {'A', 'B'}, 'Missing Q/V factor')
        for factor, receipt in factors.items():
            source = previous[target, factor] if idx else None
            require(receipt['source'] == source and receipt['initialized'] == (source or receipt['allocated']),
                    'Factor not initialized from previous training: ' + target + '/' + factor)
            value = projection['state'][f'{factor}.{idx}']
            require(torch.isfinite(value).all().item(), 'Nonfinite trained Q/V factor')
            trained[target, factor] = tensor_digest(value)
            if factor == 'B':
                require(torch.count_nonzero(value).item() > 0, 'Untrained zero B factor')
                changed += trained[target, factor] != receipt['initialized']
    require(changed > 0, f'No learned change from initialized B at stage {idx}')
    return trained, {'stage': idx, 'task': task, 'source_stage': row['source_stage'],
                     'initialized_factors': len(trained), 'exact_previous_qv': bool(idx),
                     'older_frozen': True, 'independent_storage': bool(idx), 'proof': str(path),
                     'proof_sha256': digest, 'learned_B_tensors_changed': changed}


def collect(name):
    job = os.environ['SLURM_JOB_ID']
    dataset = DATASETS[name]
    original = COLD / f'summary-{name}.json'
    baseline_sha = sha256(original)
    baseline = load(original)
    require(baseline['ok'] is True and len(baseline['runs']) == 1, 'Missing reverse cold summary')
    old = baseline['runs'][0]
    prior = COLD / 'runs' / name
    require(old['run'] == str(prior) and old['ok'] and old['reload_exact'] and old['frozen_experts_unchanged']
            and old['profile']['task_order'] == 'reverse', 'Uncertified or wrong reverse control')
    run = WARM / 'runs' / name
    reload_path = WARM / 'runs' / (name + '-reload') / 'reload.json'
    current = validate_run(run, reload_path)
    cfg = current['profile']
    require(old['profile'] == cfg, 'Cold and warm profiles differ')
    prep_path = WARM / 'preparation.json'
    prep = load(prep_path)
    require(prep['ok'] is True, 'Incomplete preparation')
    pins = prep['datasets'][dataset]
    provenances = []
    for root, report, key in ((COLD, old, 'cold_sha256'), (WARM, current, 'new_sha256')):
        readiness = root / f'readiness-{dataset}.json'
        require(sha256(readiness) == pins[key], 'Readiness differs from preparation: ' + str(readiness))
        ready = authenticate_readiness(readiness)
        expected = ours_config(ready, dataset + '-standard', None, 'full',
                               eval_split='both' if dataset == 'vqav2' else 'test', task_order='reverse')
        require(cfg == expected and cfg['tasks'] == list(reversed(ready['tasks'])),
                'Stage order or profile differs from authenticated reverse standard profile')
        run_dir = Path(report['run'])
        prov = checked_json(run_dir / 'provenance.json', report['provenance_sha256'])
        require(prov['ok'] is True and prov['profile'] == cfg and prov['source_files_sha256'] == ready['files_sha256']
                and prov['model_files_sha256'] == ready['model_files_sha256'], 'Training/readiness identity mismatch')
        require(prov['native_train_argv'] == [cfg['module'], *ours_flags(cfg, run_dir / 'snap')],
                'Native training arguments differ from paired profile')
        provenances.append(prov)
    op, cp = provenances
    require(cp['model_files_sha256'] == op['model_files_sha256'], 'Cold and warm models differ')
    tasks = cfg['tasks']
    previous = {}
    proofs = []
    coverage = []
    for idx, task in enumerate(tasks):
        previous, proof = stage_proof(run, idx, task, cp, previous)
        proofs.append(proof)
        for split in (('test', 'val') if cfg['eval_split'] == 'both' else (cfg['eval_split'],)):
            key = ('val_' if split == 'val' else '') + f'question_ids_stage_{idx:02d}.json'
            old_ids = checked_json(prior / 'snap' / key, op['json_artifacts_sha256'][key])
            new_ids = checked_json(run / 'snap' / key, cp['json_artifacts_sha256'][key])
            require(list(new_ids) == list(old_ids) == tasks[:idx + 1] and new_ids == old_ids,
                    f'Ordered paired coverage mismatch at {idx}/{split}')
            coverage.append({'stage': idx, 'split': split, 'tasks': {
                t: {'count': len(ids), 'ids_sha256': ids_digest(ids)} for t, ids in new_ids.items()}})
    pairing = {'baseline_summary': str(original), 'baseline_summary_sha256': baseline_sha,
               'baseline_run': str(prior), 'baseline_provenance_sha256': old['provenance_sha256'],
               'readiness_sha256': pins['new_sha256'], 'cold_readiness_sha256': pins['cold_sha256'],
               'preparation_sha256': sha256(prep_path), 'reload_sha256': sha256(reload_path),
               'treatment': 'previous-task-qv-A-and-B', 'stage_proofs': proofs,
               'ordered_coverage': coverage, 'slurm_job': job}
    dump(WARM / f'summary-{name}.json', {'ok': True, 'runs': [current], 'pairing': pairing})
    print('ORDER_WARM_PAIR_PASS', name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=DATASETS)
    collect(parser.parse_args().name)
