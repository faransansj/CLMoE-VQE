"""Publish a pair only after native strict summary, initialization, and ordered-coverage checks."""
import json
import os
from pathlib import Path
import sys

from prepare import OLD, ROOT, dump, require, sha256
from summarize_ours_vlt5 import validate_run
from scot_protocol import ids_digest
from previous_qv import tensor_digest
import torch


def load(path):
    return json.loads(path.read_text())


def collect(name, original_file):
    run = ROOT / 'runs' / name
    reload = ROOT / 'runs' / (name + '-reload') / 'reload.json'
    current = validate_run(run, reload)
    original = OLD / 'a' / original_file
    require(sha256(original) == sha256(ROOT / 'expected' / original_file), 'Baseline summary SHA differs from archived local evidence')
    baseline = load(original)
    require(baseline['ok'] is True and len(baseline['runs']) == 1, 'Missing original native report')
    old = baseline['runs'][0]
    cfg = current['profile']
    require(cfg == old['profile'] and old['ok'] and old['reload_exact'] and old['frozen_experts_unchanged'], 'Profile or baseline gate mismatch')
    prior = Path(old['run'])
    require(prior.parent == OLD / 'a/runs' and prior.name == name, 'Wrong baseline identity')
    old_prov = prior / 'provenance.json'
    require(sha256(old_prov) == old['provenance_sha256'], 'Baseline provenance changed')
    op, cp = load(old_prov), load(run / 'provenance.json')
    def argv(prov, snap):
        flags = list(prov['native_train_argv']); pos = flags.index('--output') + 1
        require(flags[pos] == str(snap), 'Wrong output path'); flags[pos] = '<isolated snap>'
        return flags
    require(argv(op, prior / 'snap') == argv(cp, run / 'snap'), 'Native arguments differ')
    ident = 'readiness-' + cfg['dataset'] + '.json'
    ready = load(ROOT / ident)
    require(cp['source_files_sha256'] == ready['files_sha256'] and cp['model_files_sha256'] == op['model_files_sha256'], 'Source or model identity mismatch')
    pairs = []
    coverage = []
    prev_weights = None
    stage_paths = sorted((run / 'snap').glob('ours_stage_*.pth'))
    for idx, task in enumerate(cfg['tasks']):
        path = run / 'snap' / f'warm_init_{idx:02d}.json'
        require(sha256(path) == cp['json_artifacts_sha256'][path.name], 'Init proof has changed')
        row = load(path)
        require(row['stage'] == idx and row['source_stage'] == (idx - 1 if idx else None) and row['older_frozen'] is True and row['independent_storage'] is bool(idx), 'Bad initialization event')
        state = torch.load(stage_paths[idx], map_location='cpu')['bank']['projections']
        require(set(row['targets']) == set(state) and len(state) == 72, 'Missing Q/V tensor')
        trained = {}
        changed = 0
        for target, projection in state.items():
            require(set(row['targets'][target]) == {'A', 'B'}, 'Missing LoRA factor')
            for factor in ('A', 'B'):
                receipt = row['targets'][target][factor]
                source = prev_weights[target, factor] if idx else None
                require(receipt['source'] == source and receipt['initialized'] == (source or receipt['allocated']), 'Initialization differs from previous trained checkpoint')
                value = projection['state'][f'{factor}.{idx}']
                require(torch.isfinite(value).all().item(), 'Nonfinite trained Q/V factor')
                trained[target, factor] = tensor_digest(value)
                if factor == 'B':
                    require(torch.count_nonzero(value).item() > 0, 'Untrained zero B factor')
                    changed += trained[target, factor] != receipt['initialized']
        require(changed > 0, 'No learned change from inherited B at stage ' + str(idx))
        pairs.append({'stage': idx, 'task': task, 'source_stage': row['source_stage'], 'initialized_factors': 144, 'exact_previous_qv': bool(idx), 'older_frozen': True, 'independent_storage': bool(idx), 'proof': str(path), 'proof_sha256': sha256(path), 'learned_B_tensors_changed': changed})
        prev_weights = trained
        for split in (('test', 'val') if cfg['eval_split'] == 'both' else (cfg['eval_split'],)):
            key = ('val_' if split == 'val' else '') + f'question_ids_stage_{idx:02d}.json'
            new_ids, old_ids = (load(p / 'snap' / key) for p in (run, prior))
            require(sha256(run / 'snap' / key) == cp['json_artifacts_sha256'][key] and sha256(prior / 'snap' / key) == op['json_artifacts_sha256'][key], 'Changed coverage artifact')
            require(list(new_ids) == cfg['tasks'][:idx + 1] and new_ids == old_ids, 'Ordered paired coverage mismatch')
            coverage.append({'stage': idx, 'split': split, 'tasks': {t: {'count': len(q), 'ids_sha256': ids_digest(q)} for t, q in new_ids.items()}})
    prep = ROOT / 'preparation.json'
    require(load(prep)['datasets'][cfg['dataset']]['new_sha256'] == sha256(ROOT / ident), 'Unauthenticated treatment readiness')
    result = {'ok': True, 'runs': [current], 'pairing': {'baseline_summary': str(original), 'baseline_summary_sha256': sha256(original), 'baseline_run': str(prior), 'baseline_provenance_sha256': sha256(old_prov), 'readiness_sha256': sha256(ROOT / ident), 'preparation_sha256': sha256(prep), 'reload_sha256': sha256(reload), 'treatment': 'previous-task-qv-A-and-B', 'stage_proofs': pairs, 'ordered_coverage': coverage, 'slurm_job': os.environ['SLURM_JOB_ID']}}
    dump(ROOT / ('summary-' + name + '.json'), result)
    print('A_WARM_PAIR_PASS', name, flush=True)


if __name__ == '__main__':
    collect(*sys.argv[1:])
