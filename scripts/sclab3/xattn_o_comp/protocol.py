"""Pinned NExT composition populations, relocatable native checkout and fold metrics."""
import json
import math
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TOOLS = REPO / 'scripts/yonsei_dc1/ours'
sys.path[:0] = list(map(str, (TOOLS, TOOLS.parent, TOOLS/'topk_calib', TOOLS/'factorial_a')))
from ours_protocol import ours_config, ours_flags
from prepare_scot_protocol_assets import literal, selection
from replay_trace import digest, require, sha
from calibrate import RULES

TASKS = 'CW TN TC DL DB DC DO CH'.split()
FOLDS = 'G0 G1 G2 G3 G4'.split()
LABELS = ('all', 'novel', 'seen')
READINESS = REPO / 'artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/readiness-nextqa.json'
READINESS_SHA = '07b881ad52ece70bd6bab650e7692b8d59ac8c74625294fb090c8dbe64057062'
TARGET = 'qv-decoder-cross-o-v1'
METHOD = 'sclab3-nextqa-composition-warm-qv-cross-o-r8-a16-lr1e3-v1'
ENV_FREEZE_SHA = 'dd38628396258b3cf10da3938bf835de106dd683cec86ceb8206634b23441210'


def pinned_environment():
    from importlib.metadata import distributions
    freeze = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
    require(digest(freeze) == ENV_FREEZE_SHA, 'Environment differs from the 70 distributions used by #2985408')
    return freeze


def read(path):
    with path.open() as stream:
        return json.load(stream)


def publish(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def reference():
    require(sha(READINESS) == READINESS_SHA, 'Changed frozen #2985408 readiness')
    ready = read(READINESS)
    require(ready['tasks'] == TASKS and list(ready['groups']) == FOLDS, 'Wrong native protocol')
    return ready


def profile(ready, fold):
    cfg = ours_config(ready, 'nextqa-composition', fold, 'full', mode='expand', eval_split='test')
    require(cfg['seed'] == 6666 and cfg['expected_group_segments'] == 33 and not cfg['memory'], 'Wrong composition profile')
    return dict(cfg, lr=.001, target_profile=TARGET)


def flags(cfg, snap):
    return [*ours_flags(cfg, snap), '--ours_decoder_cross_o']


def parts(fold, split, stage=7):
    """Native loader order, including the five-group CW calibration anchor."""
    require(fold in FOLDS and split in ('train', 'val', 'test') and 0 <= stage < len(TASKS), 'Wrong selection')
    for i, task in enumerate(TASKS[:stage+1]):
        if split == 'test':
            yield task, None
            if i:
                for group in FOLDS:
                    yield task, group
        else:
            for group in FOLDS:
                if not i or group != fold:
                    yield task, group


def population(ready, split, task, group):
    row = ready['selection'][split][task]
    return row['all'] if group is None else row['groups'][group]


def dimensions(ready, fold):
    return {s: {label: sum(population(ready, s, task, group)['count'] for task, group in parts(fold, s)
                           if label == ('eligible' if s != 'test' else 'all' if group is None else 'novel' if group == fold else 'seen'))
                for label in (('eligible',) if s != 'test' else LABELS)} for s in ('train', 'val', 'test')}


def materialize(assets, output, fold):
    """Use real (not symlinked) Python files: native loaders resolve __file__ to find data."""
    ready = reference()
    code = output / 'native'
    code.mkdir()
    data = assets / 'datasets'
    resources = assets / 'resources/nltk'
    model = assets / 'model'
    verified = {}

    def check(path, expected):
        require(sha(path) == expected, f'Wrong bytes: {path}')
        verified[str(path.relative_to(assets))] = expected

    for name, expected in ready['files_sha256'].items():
        # Non-executed web assets, legacy VQAv2 drivers and shell launchers are not dependencies.
        if not (name in ('Question_type_nextqa.py', 'VL-T5/nextqa/stopwords.txt') or
                name.startswith(('ours_core/', 'VL-T5/nextqa/')) and name.endswith(('.py', '.zip')) or
                name in {'VL-T5/src/'+n+'.py' for n in ('ours_trainer','ours_vlt5','previous_qv','warm_decoder_cross_o')}):
            continue
        source = assets / 'sources/nextqa' / name
        check(source, expected)
        target = code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == '.py':
            shutil.copyfile(source, target)
        else:
            target.symlink_to(source)
    for name, expected in ready['model_files_sha256'].items():
        check(model / name, expected)
    for old, spec in ready['inputs'].items():
        path = Path(old)
        for historical, destination in [(ready['datasets'], data), (ready['nltk_data'], resources)]:
            if path.is_relative_to(historical):
                check(destination/path.relative_to(historical), spec['sha256'])
                break  # input archives are not used by the native runtime
    native_defs = code/'Question_type_nextqa.py'
    require(literal(native_defs, 'All_Q') == TASKS and literal(native_defs, 'All_V') == ready['groups'], 'Native task/group constants changed')
    actual, _ = selection(data, 'nextqa', TASKS, ready['groups'])
    require(actual == ready['selection'], 'Raw CSV IDs/categories differ from the released populations')
    (code/'datasets').symlink_to(data)
    (code/'models').mkdir()
    (code/'models/t5-base').symlink_to(model)
    cfg = profile(ready, fold)
    details = dict(campaign=METHOD, fold=fold, readiness_sha256=READINESS_SHA, profile=cfg,
                   dimensions=dimensions(ready, fold), input_sha256=verified)
    publish(output/'population.json', details)
    return details


def relocated(assets, output):
    ready = reference()
    ready.update(code=str(output/'native'), datasets=str(assets/'datasets'), model=str(assets/'model'),
                 nltk_data=str(assets/'resources/nltk'))
    return ready


def curve(matrix, label):
    # Import only the pure metric module; no torch/GPU required for aggregation.
    from metrics import ap_forget_bwt_max
    require(label in LABELS and list(matrix) == TASKS, 'Missing chronological stages')
    kept = TASKS if label == 'all' else TASKS[1:]
    require(label == 'all' or matrix['CW'] == {}, 'CW must not be scored for composition')
    out = [] if label == 'all' else [None]
    for i in range(len(kept)):
        tasks = kept[:i+1]
        point = ap_forget_bwt_max({t: matrix[t] for t in tasks}, tasks)
        out.append(dict(point, acquisition=sum(matrix[t][t] for t in tasks)/len(tasks), n_tasks=len(tasks)))
    last = dict(out[-1], per_task_BWT={t: matrix[kept[-1]][t]-matrix[t][t] for t in kept[:-1]})
    return last, out


# metrics.py is pure Python. Avoid importing ours_core.__init__ in CPU-only collection.
sys.path.append(str(REPO / 'ours_core'))


def cells_from(matrices):
    cells = {}
    require(set(matrices) == {'hard','cal'}, 'Need matched hard and calibrated trajectories')
    for policy, by_label in matrices.items():
        require(set(by_label) == set(LABELS), 'Missing matrix subset')
        metrics, curves = {}, {}
        for label, mat in by_label.items():
            metrics[label], curves[label] = curve(mat, label)
        cells[policy] = dict(matrices=by_label, metrics=metrics, curves=curves)
    return cells


EVIDENCE = ('population.json', 'first-optimizer-step.json', 'training.json', 'strict-reload.json', 'validation-selection.json',
            'val-decisions.jsonl.gz', 'frozen.json', 'evaluation.json',
            *(f'decisions-{i:02}.jsonl.gz' for i in range(len(TASKS))))


def verify_selection(val):
    rows = val['grid']
    require(len(rows) == len(RULES) == 85 and
            [(r['rule'],r['g'],r['lam'],r['tau']) for r in rows] == RULES and
            all(math.isfinite(r['objective']) and 0 <= r['runner_rate'] <= 1 for r in rows), 'Invalid validation grid')
    # All candidates score the same n questions, so call-rate ordering equals call-count ordering.
    require(val['chosen'] == min(rows, key=lambda r: (-r['objective'],r['runner_rate'],r['lam'],
            math.inf if r['tau'] is None else r['tau'],r['g'] != 'sum')), 'Wrong validation-only winner')


def macro_mean(records):
    require(set(records) == set(FOLDS), 'Five distinct object folds required')
    return {p: {l: {k: sum(records[f]['metrics'][p][l][k] for f in FOLDS)/len(FOLDS)
                    for k in ('AP','acquisition','Forget','BWT')} for l in LABELS} for p in ('hard','cal')}


def aggregate(root):
    ready = reference()
    records = {}
    for fold in FOLDS:
        path = root / fold
        summary = read(path/'summary.json')
        require(summary['gate'] == 'passed' and summary['fold'] == fold and summary['campaign'] == METHOD and
                summary['profile'] == profile(ready,fold) and summary['dimensions'] == dimensions(ready,fold), 'Wrong fold certificate: '+fold)
        require(set(summary['evidence_sha256']) == set(EVIDENCE), 'Missing fold evidence')
        for name, checksum in summary['evidence_sha256'].items():
            require(sha(path/name) == checksum, 'Changed fold evidence: '+name)
        evaluation = read(path/'evaluation.json')
        val = read(path/'validation-selection.json')
        verify_selection(val)
        expected = {t+':'+g:population(ready,'val',t,g)['count'] for t,g in parts(fold,'val')}
        require(val['counts'] == expected and val['split'] == 'val' and val['fold'] == fold and
                val['n'] == sum(expected.values()) and len(val['grid']) == len(RULES) == 85 and
                val['decisions_sha256'] == summary['evidence_sha256']['val-decisions.jsonl.gz'] and
                val['training_sha256'] == summary['evidence_sha256']['training.json'] and
                evaluation['selection_sha256'] == summary['evidence_sha256']['validation-selection.json'] and
                evaluation['frozen_sha256'] == summary['evidence_sha256']['frozen.json'] and
                read(path/'strict-reload.json')['exact'] is True, 'Wrong fold-specific gate/selection')
        for i, stage in enumerate(evaluation['stages']):
            require((stage['stage'],stage['task']) == (i,TASKS[i]) and
                    stage['trace_sha256'] == summary['evidence_sha256'][f'decisions-{i:02}.jsonl.gz'] and
                    [(r['task'],r['group'],r['n'],r['ids_sha256']) for r in stage['parts']] ==
                    [(t,g,population(ready,'test',t,g)['count'],population(ready,'test',t,g)['ids_sha256'])
                     for t,g in parts(fold,'test',i)], 'Incomplete test stage coverage')
        require(len(evaluation['stages']) == len(TASKS), 'Incomplete stage trajectory')
        require(evaluation['fold'] == fold and evaluation['strict_hard_stage_parity'] is True and
                summary['cells'] == cells_from(evaluation['matrices']), 'Inconsistent paired evaluation: '+fold)
        records[fold] = dict(sha256=sha(path/'summary.json'), metrics={p: c['metrics'] for p,c in summary['cells'].items()},
                             chosen=val['chosen'], dimensions=summary['dimensions'])
    return dict(campaign=METHOD, gate='passed', folds=records, macro_mean=macro_mean(records))
