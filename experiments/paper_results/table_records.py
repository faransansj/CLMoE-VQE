"""Collect full Protocol A test matrices. No paper or test-oracle numbers enter aggregate tables."""
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / 'artifacts/yonsei-dc1'
RESULTS = HERE / 'results'
TABLES = HERE / 'tables'
# Import the official pure-Python implementation without importing the torch training package.
sys.path.insert(0, str(REPO / 'ours_core'))
from metrics import ap_forget_bwt_max

SIX = ('q_location', 'q_count', 'q_action', 'q_color', 'q_type', 'q_subcategory')
FOLDS = {'vqav2': tuple(f'G{i}' for i in range(1, 6)), 'nextqa': tuple(f'G{i}' for i in range(5))}
DATASETS = tuple(FOLDS)
SELECTORS = {'hard': 'top-1', 'sum': 'sum top-2', 'mean': 'mean top-2', 'cal': 'calibrated top-2', 'oracle2': 'generated task oracle (diagnostic)'}
SINGLE = 'Single LoRA (no expansion)'


def training_budget(run, path):
    return dict(budget_source=rel(path)+'#/runs/0/resources',
                trainable_parameters=run['resources']['trainable_parameters'],
                stored_adapter_parameters=run['resources']['stored_parameters'])


def ours(init, variant):
    return f'Ours ({init}, {SELECTORS[variant]})'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def rel(path):
    return str(path.relative_to(REPO))


def write_csv(path, fields, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', newline='', encoding='utf8') as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k: 'NA' if row.get(k) is None else row[k] for k in fields})


@dataclass
class Record:
    ident: str
    method: str
    dataset: str
    fold: str | None
    seed: int
    subset: str
    tasks: list
    matrix: dict
    source: Path
    pointer: str
    proof: dict
    metrics: dict
    curve: list


def record(key, method, prof, subset, matrix, path, pointer, proof, expected=None):
    ds, tasks, fold, seed = (prof[k] for k in ('dataset', 'tasks', 'fold', 'seed'))
    require(ds in FOLDS and (fold is None or fold in FOLDS[ds]) and isinstance(seed, int), key)
    require(subset in (('all',) if fold is None else ('all', 'novel', 'seen')), key)
    require(list(matrix) == tasks and len(tasks) == (10 if ds == 'vqav2' else 8), key)
    kept = tasks if subset == 'all' else tasks[1:]
    curve = []
    for i, t in enumerate(tasks):
        seen = [q for q in tasks[:i+1] if q in kept]
        require(set(matrix[t]) == set(seen), f'{key}: incomplete or non-native triangle, stage {t}')
        if not seen:
            curve.append(None)
            continue
        m = ap_forget_bwt_max({s: matrix[s] for s in seen}, seen)
        m.update(acquisition=mean(matrix[q][q] for q in seen), n_tasks=len(seen))
        curve.append(m)
    m = dict(curve[-1])
    m['old_task_final'] = mean(matrix[tasks[-1]][q] for q in kept[:-1])
    if ds == 'vqav2' and subset != 'all':
        m['supplementary_6type_AP'] = mean(matrix[tasks[-1]][q] for q in SIX)
        # All six supplementary tasks precede the actual final stage. Keep all
        # intervening stages when taking the past maximum; do not truncate the stream.
        m['supplementary_6type_Forget'] = mean(
            max(matrix[t][q] for t in tasks[tasks.index(q):-1]) - matrix[tasks[-1]][q] for q in SIX)
        m['supplementary_6type_acquisition'] = mean(matrix[q][q] for q in SIX)
    if expected:
        for k in expected.keys() & m.keys():
            require(math.isclose(m[k], expected[k], rel_tol=0, abs_tol=1e-8), f'{key}: {k} disagrees with archived metric')
    return Record(key, method, ds, fold, seed, subset, tasks, matrix, path, pointer, proof, m, curve)


def collect():
    records = []
    certified_tasks = {}
    for ds, short in zip(DATASETS, ('VQA', 'NQA')):
        for fold in (None, *FOLDS[ds]):
            name = f'A-{short}-' + (f'COMP-{fold}' if fold else 'STD')
            pair_path = ART / f'factorial-20261123/a/pairs/{name}.json'
            pair = load(pair_path)
            require(pair['complete'] and pair['attempt'] == 'full02', name)
            for init in ('cold', 'warm'):
                path = ART / f'topk-calib-20261123/banks/{name}/{init}/calib.json'
                doc = load(path); p = doc['profile']; origin = pair['source'][init]
                require(doc['complete'] and doc['pair_sha256'] == digest(pair_path) and
                        doc['test_bank_sha256'] == origin['bank_sha256'] and
                        (doc['run_id'], doc['init'], p['dataset'], p['fold']) == (name, init, ds, fold), str(path))
                # eval_split describes the source training archive, not the calibration val/test outputs.
                require(p['scope'] == 'full' and p['eval_split'] in ('test', 'both'), name)
                certified_tasks[ds] = p['tasks']
                proof = dict(pair=rel(pair_path), pair_sha256=doc['pair_sha256'], bank_sha256=doc['test_bank_sha256'],
                             checkpoints=[s['checkpoint_sha256'] for s in origin['stages']],
                             training_summary=origin['summary'], calibration_job=doc['job'], bank_job=origin['job'],
                             seed=p['seed'], validation_rule=doc['val']['chosen']['rule'],
                             validation_trace_sha256=doc['val']['decisions_sha256'])
                summary_ref = origin['summary']
                directory = ART/('ours-campaign' if init=='cold' else 'improvements-20261120/a')
                budget_path = directory/Path(summary_ref['path']).name
                require(digest(budget_path)==summary_ref['sha256'], f'{name}: training summary changed')
                train, = load(budget_path)['runs']
                hashes = {Path(c['path']).name:c['sha256'] for c in train['checkpoint_hashes']}
                require([hashes[f'ours_stage_{i:02d}_{t}.pth'] for i,t in enumerate(p['tasks'])] == proof['checkpoints'],
                        f'{name}: budget not paired to evaluated checkpoints')
                proof.update(training_budget(train,budget_path))
                for variant in SELECTORS:
                    cell = doc['cells'][variant]
                    for label, matrix in cell['matrices'].items():
                        records.append(record(f'{name}/{init}/{variant}/{label}', ours(init, variant), p, label,
                                              matrix, path, f'/cells/{variant}/matrices/{label}', proof, cell['metrics'][label]))
    # Full no-expansion rows, not the similarly named smoke runs. Single-fold controls are not five-fold estimates.
    for job in ('2758634', '2758637', '2758430', '2758433'):
        path = ART / f'ours-campaign/summary-{job}.json'
        summary = load(path); r, = summary['runs']; p = r['profile']; name = Path(r['run']).name
        require(summary['ok'] and r['ok'] and r['reload_exact'] and not r['diagnostic_only'] and
                p['scope'] == 'full' and p['mode'] == 'no_expansion' and p['tasks'] == certified_tasks[p['dataset']], name)
        for label, matrix in r['matrices']['test'].items():
            proof = dict(provenance_sha256=r['provenance_sha256'], checkpoints=r['checkpoint_hashes'], summary_job=job)
            proof.update(training_budget(r,path))
            records.append(record(f'{name}/{label}', SINGLE, p, label, matrix, path, f'/runs/0/matrices/test/{label}', proof, r['metrics']['test'][label]))
    for path in sorted((RESULTS / 'baselines').glob('*.json')):
        r = load(path)
        require(r['tasks'] == certified_tasks[r['dataset']] and r['provenance'], f'{path}: non-matching task order or missing provenance')
        records.append(record(path.stem, r['method'], r, r['subset'], r['matrix'], path, '/matrix', r['provenance']))
    require(len({(r.dataset, r.method, r.seed, r.fold, r.subset) for r in records}) == len(records), 'Duplicate method/seed/fold/subset')
    return records


def write_records(records):
    manifest = {}; stages = []; tasks = []; final = []; finals = []
    source_hashes = {p: digest(p) for p in {r.source for r in records}}
    for r in records:
        ident = dict(matrix_id=r.ident, dataset=r.dataset, method=r.method, seed=r.seed, fold=r.fold, subset=r.subset)
        manifest[r.ident] = dict(**ident, tasks=r.tasks, source=rel(r.source), source_sha256=source_hashes[r.source],
                                 json_pointer=r.pointer, upstream=r.proof)
        for i, stage in enumerate(r.tasks):
            if r.curve[i] is None:
                continue
            stages.append(dict(**ident, learned_tasks=i+1, stage=stage, **r.curve[i]))
            for j, task in enumerate(r.tasks[:i+1]):
                if task not in r.matrix[stage]:
                    continue
                score = r.matrix[stage][task]
                tasks.append(dict(**ident, learned_tasks=i+1, stage=stage, task_number=j+1, task=task, score=score))
                if i == len(r.tasks)-1:
                    final.append(dict(**ident, task_number=j+1, task=task, final_score=score,
                                      acquisition_score=r.matrix[task][task], final_minus_acquisition=score-r.matrix[task][task]))
        finals.append(dict(**ident, **r.metrics))
    base = ['matrix_id','dataset','method','seed','fold','subset']
    met = ['n_tasks','AP','Forget','BWT','acquisition']
    write_csv(RESULTS/'task_matrices.csv', base+['learned_tasks','stage','task_number','task','score'], tasks)
    write_csv(RESULTS/'stage_metrics.csv', base+['learned_tasks','stage']+met, stages)
    write_csv(RESULTS/'taskwise_final.csv', base+['task_number','task','final_score','acquisition_score','final_minus_acquisition'], final)
    write_csv(RESULTS/'run_metrics.csv', base+met+['old_task_final','supplementary_6type_AP',
              'supplementary_6type_Forget','supplementary_6type_acquisition'], finals)
    (RESULTS/'table_matrix_sources.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
