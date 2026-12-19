"""Sealed NExT-QA validation scoring for Stage 0-A (WUPS percentages, no test data)."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

from ours_core.metrics import ap_forget_bwt_max


TASKS = ('CW', 'TN', 'TC', 'DL', 'DB', 'DC', 'DO', 'CH')
TAUS = (0.1, 0.2, 0.3, 0.5, 1.0)
ARMS = tuple(f'S0-{i}' for i in range(5))
ADAPTIVE_ARMS = ('S0-5', 'S0-6', 'S0-7')
ADAPTIVE_PARAMETERS = (2816 + 1) * 128 + (128 + 1) * 9
GATE_DIR = Path(__file__).resolve().parents[2] / 'artifacts/yonsei-dc1/come-router-gate-3075311'
VERDICT_SHA256 = '1d496b11e22e8c4ad90a0b9a535ceaba2107e989c4803f90b17c7342ce862d38'
ANCHOR_PARAMETERS = 2_613_504 * 8
COME_PARAMETERS = 1_581_312 + 442_368 * 8
FFN_STAGES_SHA = 'c63833292b3c137dd9a3896c830b197355bb0ff0e4b08b2dcb0e35b6dc12ba1e'
FFN_PREDICTIONS_SHA = 'adb1016415c3311f7e9b618a505d93bdf474c9dee07bd35246f02f546307ae1f'
STABLE_STAGES_SHA = 'e7ac7fd39ec4509fff378b9b2011ee1325cf4288dc409cee14646dd701f9f42e'
STABLE_PREDICTIONS_SHA = '37f15fe4547a48a1b32b3ca3380edd8393b621394e29700655d5fb49dba0f1ec'
POLICIES = {'S0-9': 'adaptive-k', 'S0-10': 'confidence', 'S0-11': 'layer-wise'}
REFITS = {'S0-12': 'joint', 'S0-13': 'shared-private', 'S0-14': 'learned-blocks', 'S0-15': 'diversity'}
JOINT = ('S0-12', 'S0-13', 'S0-15')
# Each training run yields one endpoint trajectory and its group-mean counterpart.
ANSWER_PAIRS = {'S0-8R': 'S0-17', 'S0-16': 'S0-18'}
ANSWER_ARMS = (*ANSWER_PAIRS, *ANSWER_PAIRS.values())
ANSWER_STUDIES = {'S0-19': 'weighted-mean', 'S0-20': 'adaptive-rank',
                  'S0-21': 'answer-distillation', 'S0-22': 'mean-with-learned-blocks'}
MEAN_STAGES_SHA = '9861b76b605669e29bca7c45519984957d12aff3abab6942c3270a08e63bd460'
LAYER_STAGES_SHA = '49b597399e37f48354e059bcd33ff5f000099f4a91c49f7d3b38d803a8cd1264'


@lru_cache(maxsize=8192)
def half(question_id):
    """Parity of the SHA-256 integer in network byte order (not Python's hash)."""
    return 'AB'[hashlib.sha256(question_id.encode('utf-8')).digest()[-1] & 1]


@lru_cache(maxsize=65536)
def _wups(native_wups, prediction, reference):
    return float(native_wups(prediction, reference, 0))


def native_val_wups(evaluator, question_id, answer):
    """Unrounded 0..1 credit. The pinned evaluate_raw unconditionally opens test refs.

    Use its exact prediction/reference normalization and get_wups(..., 0), with
    only this validation annotation. Native exact-match types CC/CB are NOT DC/DB.
    """
    datum = evaluator.dataset.id2datum[question_id]
    if datum['type'] not in TASKS or question_id != f"{datum['video']}_{datum['qid']}":
        raise ValueError(f'Not an official NExT-QA validation annotation: {question_id}')
    return _answer_wups(evaluator, answer, datum['answer'])


def _answer_wups(evaluator, answer, reference):
    """Score one explicit annotation; repeated training IDs need not share a reference."""
    text = answer.replace('\n', ' ').replace('\t', ' ').strip()
    prediction = evaluator.remove_stop(evaluator.processDigitArticle(evaluator.processPunctuation(text)))
    reference = evaluator.remove_stop(reference)
    return _wups(sys.modules[type(evaluator).__module__].get_wups, prediction, reference)


def _pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Sealed receipt differs: {path}')
    return json.loads(raw)


def _population():
    verdict = _pinned(GATE_DIR / 'verdict.json', VERDICT_SHA256)
    receipt = _pinned(GATE_DIR / 'nextqa.json', verdict['datasets']['nextqa']['receipt_sha256'])
    return {task: {qid for qid, _, _ in receipt['parts'][task]['validation']} for task in TASKS}


def _split(population, part):
    return {t: {q for q in ids if half(q) == part} for t, ids in population.items()}


def _jsonl(path, receipts=None):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    if receipts is not None:
        receipts[f'{path.parent.name}/{path.name}'] = digest.hexdigest()


def _add(cell, row):
    q, value = row['question_id'], row['wups']
    if not isinstance(q, str) or q in cell:
        raise ValueError(f'Invalid/duplicate question_id in prediction cell: {q}')
    if (row['split'] != 'val' or not isinstance(row['answer'], str)
            or type(value) not in (float, int) or not 0 <= value <= 1):
        raise ValueError(f'Not a scored native val answer: {q}')
    cell[q] = value


def _mean(values):
    return math.fsum(values) / len(values)


def _percent(cell, ids, *, subset=False):
    if not ids or not (cell.keys() >= ids if subset else cell.keys() == ids):
        raise ValueError('Prediction population differs from required validation question IDs')
    return math.fsum(cell[q] for q in ids) / len(ids) * 100


def _add_candidate(grid, row):
    tau, task = row['tau'], row['task']
    if (row['stage'] != TASKS[-1] or row['phase'] != 'post' or half(row['question_id']) != 'A'
            or type(tau) not in (int, float) or tau not in TAUS or task not in TASKS):
        raise ValueError('Tau selection requires final-stage, half A, fixed-grid predictions')
    _add(grid[tau, task], row)


def _selection(grid, pop_a):
    # Task-macro (not question-micro) AP8; deterministic first/smallest tau on ties.
    ap = {tau: _mean([_percent(grid[tau, task], pop_a[task]) for task in TASKS]) for tau in TAUS}
    return {'split': 'A', 'objective': 'maximize final AP8; smallest tau on ties',
            'AP8_by_tau': ap, 'tau': max(ap, key=ap.get), 'top_k': 2}


def select_tau(rows):
    """Lock tau BEFORE running held-out inference; rejects B or incomplete candidate grids."""
    grid = defaultdict(dict)
    for row in rows:
        _add_candidate(grid, row)
    return _selection(grid, _split(_population(), 'A'))['tau']


def _validate_route(row, n_experts, *, count=None):
    ids, weights, ridge = (row.get(k) for k in ('expert_ids', 'expert_weights', 'ridge_weight'))
    k = min(2, n_experts) if count is None else count
    if (not isinstance(ids, list) or not isinstance(weights, list) or len(ids) != k or len(weights) != k
            or not all(type(i) is int and 0 <= i < n_experts for i in ids) or len(set(ids)) != k
            or not all(type(w) in (int, float) and 0 <= w <= 1 for w in weights)
            or not math.isclose(math.fsum(weights), 1., rel_tol=0., abs_tol=1e-6)
            or type(ridge) not in (int, float) or not 0 <= ridge <= 1):
        raise ValueError(f'Invalid adaptive route: {row["stage"]}/{row["question_id"]}')


def _hard_cells(rows, arm):
    post, pre = defaultdict(dict), defaultdict(dict)
    adaptive = arm in ADAPTIVE_ARMS
    merged = arm == 'S0-3' or adaptive
    for row in rows:
        stage, task = row['stage'], row['task']
        if (row['tau'] is not None or stage not in TASKS or task not in TASKS[:TASKS.index(stage) + 1]):
            raise ValueError(f'Unexpected hard prediction: {arm}/{stage}/{task}')
        if adaptive:
            _validate_route(row, TASKS.index(stage) + 1)
        if row['phase'] == 'post':
            _add(post[stage, task], row)
        elif merged and row['phase'] == 'pre_refit' and stage == task and stage != TASKS[0]:
            _add(pre[stage], row)
        else:
            raise ValueError(f'Unexpected evaluation phase: {arm}/{stage}/{row["phase"]}')
    return post, pre


def _soft_cells(rows, pop_a):
    grid, held = defaultdict(dict), defaultdict(dict)
    tested = set()
    for row in rows:
        if half(row['question_id']) == 'A':
            _add_candidate(grid, row)
        else:
            stage, task = row['stage'], row['task']
            if (row['phase'] != 'post' or stage not in TASKS or task not in TASKS[:TASKS.index(stage) + 1]
                    or type(row['tau']) not in (int, float)):
                raise ValueError('Unexpected soft half B prediction')
            tested.add(row['tau'])
            _add(held[stage, task], row)
    lock = _selection(grid, pop_a)
    if tested != {lock['tau']}:
        raise ValueError('Half B must use exactly the tau selected on half A')
    return held, lock


def _panel(cells, population, *, subset=False):
    matrix = {s: {t: _percent(cells[s, t], population[t], subset=subset) for t in TASKS[:i + 1]}
              for i, s in enumerate(TASKS)}
    metrics = ap_forget_bwt_max(matrix, TASKS)
    final = matrix[TASKS[-1]]
    return {'matrix': matrix, 'AP8': metrics['AP'], 'AP7_minus_DB': _mean([final[t] for t in TASKS if t != 'DB']),
            'max_Forget': metrics['Forget'], 'BWT': metrics['BWT'],
            'task_BWT': {t: final[t] - matrix[t][t] for t in TASKS[:-1]},
            'acquisition': _mean([matrix[t][t] for t in TASKS])}


def _distribution(values):
    return {'min': min(values), 'mean': _mean(values), 'median': median(values), 'max': max(values)}


def _stages(rows, arm):
    stages = {}
    merged = arm == 'S0-3' or arm in ADAPTIVE_ARMS
    for row in rows:
        stage = row['stage']
        if stage not in TASKS or stage in stages:
            raise ValueError(f'Invalid/duplicate stage receipt: {arm}/{stage}')
        info = {key: row[key] for key in ('train_updates', 'refit_updates', 'deployed_parameters')}
        if (any(type(n) is not int for n in info.values()) or info['train_updates'] <= 0
                or info['deployed_parameters'] <= 0 or info['refit_updates'] < 0
                or (info['refit_updates'] > 0) != (merged and stage != TASKS[0])):
            raise ValueError(f'Invalid update/deployment accounting: {arm}/{stage}')
        if arm in ADAPTIVE_ARMS:
            utility, params, stability = (row.get(k) for k in ('utility_updates', 'adaptive_parameters', 'stability_weight'))
            if (type(utility) is not int or utility != info['refit_updates']
                    or type(params) is not int or params != ADAPTIVE_PARAMETERS
                    or type(stability) not in (int, float) or stability != float(arm == 'S0-7')):
                raise ValueError(f'Invalid adaptive accounting: {arm}/{stage}')
            info.update(utility_updates=utility, adaptive_parameters=params, stability_weight=stability)
        layers = row['merge']
        if bool(layers) != merged:
            raise ValueError(f'Wrong merge diagnostics: {arm}/{stage}')
        if layers:
            if not all(type(x['projected']) is bool and all(math.isfinite(x[k]) for k in ('s', 'alpha'))
                       for x in layers.values()):
                raise ValueError(f'Invalid merge diagnostics: {stage}')
            info.update(layers=layers, projected_count=sum(x['projected'] for x in layers.values()),
                        **{k: _distribution([x[k] for x in layers.values()]) for k in ('s', 'alpha')})
        if merged and stage == TASKS[-1]:
            deployed = row['deployment']
            overhead = deployed['total_parameters'] - deployed['native_parameters'] + deployed['visual_parameters']
            if (deployed['folded_linears'] != 96 or overhead != deployed['extra_parameters']
                    or overhead != info['deployed_parameters']):
                raise ValueError('In-place deployment measurement disagrees with declared accounting')
            info['deployment'] = deployed
        stages[stage] = info
    if stages.keys() != set(TASKS):
        raise ValueError(f'Missing stage receipts: {arm}')
    return stages


def _delta(panel, baseline):
    return {k: panel[k] - baseline[k] for k in ('AP8', 'AP7_minus_DB')}


def _diagonal(pre, population, panel):
    diagonal = {}
    for task in TASKS[1:]:
        before = _percent(pre[task], population[task])
        after = panel['matrix'][task][task]
        diagonal[task] = {'pre': before, 'post': after, 'change': after - before}
    return diagonal


def _adaptive_report(root, population, pop_b, base):
    evidence, full, held, accounting, refit = {}, {}, {}, {}, {}
    deltas, exploratory, deployment = {}, {}, {}
    for i, arm in enumerate(ADAPTIVE_ARMS):
        post, pre = _hard_cells(_jsonl(root / arm / 'predictions.jsonl', evidence), arm)
        full[arm] = _panel(post, population)
        held[arm] = _panel(post, pop_b, subset=True)
        refit[arm] = _diagonal(pre, population, full[arm])
        del post, pre
        stages = _stages(_jsonl(root / arm / 'stages.jsonl', evidence), arm)
        accounting[arm] = stages
        for stage, info in stages.items():
            if info['deployed_parameters'] != base['stage_accounting']['S0-3'][stage]['deployed_parameters']:
                raise ValueError(f'Adaptive bank deployment differs from S0-3: {arm}/{stage}')
        bank = stages[TASKS[-1]]['deployed_parameters']
        deployment[arm] = {'bank_parameters': bank, 'adaptive_parameters': ADAPTIVE_PARAMETERS,
                           'total_extra_parameters': bank + ADAPTIVE_PARAMETERS}
        for split, panel, baselines in [('full', full[arm], ('S0-3', 'S0-0')),
                                        ('B', held[arm], ('S0-4', 'S0-0'))]:
            for other in baselines:
                deltas[f'{arm}_minus_{other}_{split}'] = _delta(panel, base[split][other])
        if i:
            previous = ADAPTIVE_ARMS[i - 1]
            deltas[f'{arm}_minus_{previous}_full'] = _delta(full[arm], full[previous])
        exploratory[arm] = (all(v >= 1.0 for v in deltas[f'{arm}_minus_S0-0_full'].values())
                            and full[arm]['max_Forget'] < 0.5)
    return {'full': full, 'B': held, 'stage_accounting': accounting, 'refit_diagonal': refit,
            'deltas': deltas, 'deployment': deployment, 'exploratory_by_arm': exploratory,
            'evidence_sha256': evidence}


def router_transfer_report(source, output):
    """Pair the frozen FFN source and router-only treatment on every validation cell."""
    evidence = {}
    parents = list(_jsonl(source / 'stages.jsonl', evidence))
    original, _ = _hard_cells(_jsonl(source / 'predictions.jsonl', evidence), 'S0-1')
    if (evidence[f'{source.name}/stages.jsonl'] != FFN_STAGES_SHA
            or evidence[f'{source.name}/predictions.jsonl'] != FFN_PREDICTIONS_SHA):
        raise ValueError('Not the registered S0-1 reference')
    stages = list(_jsonl(output / 'stages.jsonl', evidence))
    if [r['stage'] for r in stages] != list(TASKS):
        raise ValueError('Missing or reordered S0-8 stages')
    for i, (row, parent) in enumerate(zip(stages, parents)):
        expected = [r for r in parent['training'] if r['epoch'] == 0] if i else []
        keys = ('group', 'epoch', 'questions', 'batches', 'ids_sha256', 'group_ids_sha256')
        if (row['source_checkpoint'] != parent['checkpoint'] or row['adapter_updates'] != 0
                or row['adaptive_parameters'] != ADAPTIVE_PARAMETERS or row['stability_weight'] != 1.
                or row['deployed_parameters'] != parent['deployed_parameters']
                or row['router_memory_bytes'] != parent['router_memory_bytes']
                or len(row['refit']) != len(expected)
                or any(any(a[k] != b[k] for k in keys) or a['updates'] != b['batches'] or not math.isfinite(a['loss'])
                       for a, b in zip(row['refit'], expected))
                or row['utility_updates'] != sum(r['batches'] for r in expected)):
            raise ValueError(f'Unpaired router fit at {row["stage"]}')
    current = defaultdict(dict)
    latest = 0
    for row in _jsonl(output / 'predictions.jsonl', evidence):
        stage, task = row['stage'], row['task']
        n = TASKS.index(stage) + 1
        if task not in TASKS[:n] or row['phase'] != 'post' or row['tau'] is not None:
            raise ValueError('Unexpected S0-8 evaluation cell')
        _validate_route(row, n)
        _add(current[stage, task], row)
        if stage == TASKS[-1] and row['expert_ids'][0] == n - 1:
            latest += 1
    population = _population()
    baseline, treatment = _panel(original, population), _panel(current, population)
    delta = _delta(treatment, baseline)
    for metric in ('acquisition', 'max_Forget', 'BWT'):
        delta[metric] = treatment[metric] - baseline[metric]
    return dict(dataset='nextqa-standard', split='val', seed=10, units='WUPS percent',
                full={'S0-1': baseline, 'S0-8': treatment}, delta=delta,
                final_latest_top1=latest, final_questions=sum(map(len, population.values())),
                utility_updates=sum(s['utility_updates'] for s in stages), adapter_updates=0,
                extra_parameters=stages[-1]['deployed_parameters'] + ADAPTIVE_PARAMETERS,
                evidence_sha256=evidence, go=(min(delta['AP8'], delta['AP7_minus_DB']) >= 1.
                                             and treatment['max_Forget'] < .5))


def _check_blocks(row, n):
    if len(row['block_ids']) != 24 or len(row['block_weights']) != 24:
        raise ValueError('Incomplete T5 block routing')
    for ids, weights in zip(row['block_ids'], row['block_weights']):
        _validate_route(dict(row, expert_ids=ids, expert_weights=weights), n)
    return any(ids != row['block_ids'][0] for ids in row['block_ids'][1:])


def refit_report(source, output):
    """Match every optimizer input and evaluation ID to the frozen-router experiment."""
    arm = output.name
    setup = json.loads((output / 'setup.json').read_text())
    joint = arm in JOINT
    if (setup['arm'] != arm or setup['treatment'] != REFITS[arm] or setup['joint'] != joint
            or setup['frozen_bank'] == joint or setup['source_arm'] != 'S0-1' or setup['seed'] != 10
            or setup['train_epochs'] != 0 or setup['refit_epochs'] != 1 or not setup['stability']):
        raise ValueError('Wrong training protocol')
    evidence = {}
    parents = list(_jsonl(source / 'stages.jsonl', evidence))
    stages = list(_jsonl(output / 'stages.jsonl', evidence))
    if evidence[f'{source.name}/stages.jsonl'] != STABLE_STAGES_SHA or [s['stage'] for s in stages] != list(TASKS):
        raise ValueError('Wrong reference or incomplete refit stages')
    shared = 48 * 8 * (768 + 3072) if arm == 'S0-13' else 0
    adaptive = ADAPTIVE_PARAMETERS + (129 * 24 if arm == 'S0-14' else 0)
    for i, (old, new) in enumerate(zip(parents, stages, strict=True)):
        if (any(old[k] != new[k] for k in ('source_checkpoint', 'stage', 'utility_updates', 'router_memory_bytes',
                                           'stability_weight'))
                or new['adapter_updates'] != (old['utility_updates'] if joint else 0)
                or new['deployed_parameters'] != old['deployed_parameters'] + shared
                or new['refit_adapter_parameters'] != (4088064 + shared if joint and i else 0)
                or new['shared_parameters'] != shared or new['adaptive_parameters'] != adaptive
                or new['diversity_weight'] != (.1 if arm == 'S0-15' else 0.)
                or (joint and i and not 0 <= new['overlap'] <= 1.00001)):
            raise ValueError(f'Invalid refit receipt: {arm}/{new["stage"]}')
        for a, b in zip(old['refit'], new['refit'], strict=True):
            if not math.isfinite(b['loss']) or any(a[k] != b[k] for k in a if k != 'loss'):
                raise ValueError('Changed refit group, order, population or step count')
    base, current = defaultdict(dict), defaultdict(dict)
    switches = changes = 0
    for old, new in zip(_jsonl(source / 'predictions.jsonl', evidence),
                        _jsonl(output / 'predictions.jsonl', evidence), strict=True):
        if any(old[k] != new[k] for k in ('stage', 'task', 'phase', 'tau', 'question_id')):
            raise ValueError('Unpaired evaluation ID')
        stage, task = new['stage'], new['task']
        n = TASKS.index(stage) + 1
        _validate_route(new, n)
        if arm == 'S0-14' and _check_blocks(new, n) and stage == TASKS[-1]:
            switches += 1
        _add(base[stage, task], old)
        _add(current[stage, task], new)
        if stage == TASKS[-1]:
            changes += old['answer'] != new['answer']
    if evidence[f'{source.name}/predictions.jsonl'] != STABLE_PREDICTIONS_SHA:
        raise ValueError('Expected original S0-8 predictions')
    population = _population()
    ref, treatment = _panel(base, population), _panel(current, population)
    delta = {k: treatment[k] - ref[k] for k in ('AP8', 'AP7_minus_DB', 'max_Forget', 'BWT', 'acquisition')}
    delta['DB'] = treatment['matrix']['CH']['DB'] - ref['matrix']['CH']['DB']
    return dict(arm=arm, treatment=REFITS[arm], dataset='nextqa-standard', split='val', seed=10,
                units='WUPS percent', full={'S0-8': ref, arm: treatment}, delta=delta,
                final_questions=sum(map(len, population.values())), final_changed_answers=changes,
                final_block_id_changes=switches, evidence_sha256=evidence,
                extra_parameters=stages[-1]['deployed_parameters'] + adaptive,
                adapter_updates=sum(s['adapter_updates'] for s in stages),
                utility_updates=sum(s['utility_updates'] for s in stages),
                overlap_by_stage={s['stage']: s['overlap'] for s in stages if 'overlap' in s},
                go=min(delta['AP8'], delta['AP7_minus_DB']) >= 1. and treatment['max_Forget'] < .5)


def policy_report(source, output):
    """Pair every cell against the original S0-8 trace, including each question's gate."""
    arm = output.name
    policy = POLICIES[arm]
    setup = json.loads((output / 'setup.json').read_text())
    if (setup['arm'] != arm or setup['policy'] != policy or not setup['frozen_router']
            or not setup['frozen_bank'] or setup['source_stages_sha256'] != STABLE_STAGES_SHA
            or setup['train_epochs'] or setup['refit_epochs'] or setup['seed'] != 10):
        raise ValueError('Not a frozen S0-8 comparison')
    evidence = {}
    base, current = defaultdict(dict), defaultdict(dict)
    sizes = Counter()
    changes = switches = 0
    parents = _jsonl(source / 'predictions.jsonl', evidence)
    rows = _jsonl(output / 'predictions.jsonl', evidence)
    for parent, row in zip(parents, rows, strict=True):
        stage, task = row['stage'], row['task']
        n = TASKS.index(stage) + 1
        if (any(parent[key] != row[key] for key in ('stage', 'task', 'question_id', 'phase', 'tau'))
                or not math.isclose(parent['ridge_weight'], row['ridge_weight'], abs_tol=1e-6)):
            raise ValueError('Policy does not match the S0-8 question or gate')
        k = len(row['expert_ids'])
        if policy == 'adaptive-k':
            if not 1 <= k <= min(4, n):
                raise ValueError('Invalid adaptive expert count')
        elif policy == 'confidence':
            if k != (1 if parent['expert_weights'][0] >= .9 else 2):
                raise ValueError('Wrong confidence decision')
        else:
            if k != min(n, 2):
                raise ValueError('Invalid visual routing')
            if _check_blocks(row, n) and stage == TASKS[-1]:
                switches += 1
        _validate_route(row, n, count=k)
        if row['expert_ids'][:2] != parent['expert_ids'][:k] or min(row['expert_weights']) <= 0:
            raise ValueError('Wrong S0-8 routing prefix or padded expert')
        _add(base[stage, task], parent)
        _add(current[stage, task], row)
        if stage == TASKS[-1]:
            sizes[k] += 1
            changes += row['answer'] != parent['answer']
    if evidence[f'{source.name}/predictions.jsonl'] != STABLE_PREDICTIONS_SHA:
        raise ValueError('Expected original S0-8 predictions')
    population = _population()
    ref, treatment = _panel(base, population), _panel(current, population)
    delta = {key: treatment[key] - ref[key] for key in ('AP8', 'AP7_minus_DB', 'max_Forget', 'BWT', 'acquisition')}
    delta['DB'] = treatment['matrix']['CH']['DB'] - ref['matrix']['CH']['DB']
    return dict(arm=arm, policy=policy, dataset='nextqa-standard', split='val', seed=10, units='WUPS percent',
                full={'S0-8': ref, arm: treatment}, delta=delta, final_questions=sum(sizes.values()),
                final_changed_answers=changes, final_k_counts=dict(sorted(sizes.items())),
                final_block_id_changes=switches, evidence_sha256=evidence,
                go=min(delta['AP8'], delta['AP7_minus_DB']) >= 1. and treatment['max_Forget'] < .5)


def _report(root, population, *, adaptive=False):
    evidence = {}
    pop_a, pop_b = (_split(population, h) for h in 'AB')
    full, held, accounting, refit = {}, {}, {}, {}
    for arm in ARMS[:-1]:
        post, pre = _hard_cells(_jsonl(root / arm / 'predictions.jsonl', evidence), arm)
        full[arm] = _panel(post, population)
        accounting[arm] = _stages(_jsonl(root / arm / 'stages.jsonl', evidence), arm)
        if arm in ('S0-0', 'S0-3'):
            held[arm] = _panel(post, pop_b, subset=True)  # same B IDs for all three arms
        if arm == 'S0-3':
            refit = _diagonal(pre, population, full[arm])
        del post, pre
    soft, lock = _soft_cells(_jsonl(root / 'S0-4' / 'predictions.jsonl', evidence), pop_a)
    held['S0-4'] = _panel(soft, pop_b)
    del soft
    deltas = {'S0-3_minus_S0-0_full': _delta(full['S0-3'], full['S0-0']),
              'S0-4_minus_S0-0_B': _delta(held['S0-4'], held['S0-0']),
              'S0-4_minus_S0-3_B': _delta(held['S0-4'], held['S0-3'])}
    performance = {arm: all(d >= 1.0 for d in deltas[key].values()) for arm, key in
                   [('S0-3', 'S0-3_minus_S0-0_full'), ('S0-4', 'S0-4_minus_S0-0_B')]}
    anchor, come = (accounting[arm][TASKS[-1]]['deployed_parameters'] for arm in ('S0-0', 'S0-3'))
    forget = full['S0-3']['max_Forget']
    gates = {'performance': any(performance.values()), 'forgetting': forget < 0.5,
             'efficiency': anchor == ANCHOR_PARAMETERS and come == COME_PARAMETERS}
    result = {'dataset': 'nextqa-standard', 'split': 'val', 'seed': 10, 'tasks': TASKS, 'units': 'WUPS percent',
            'router': 'embedding', 'gate_verdict_sha256': VERDICT_SHA256, 'selection': lock,
            'evidence_sha256': evidence,
            'counts': {p: {t: len(ids) for t, ids in pop.items()} for p, pop in
                       [('full', population), ('A', pop_a), ('B', pop_b)]},
            'full': full, 'B': held, 'deltas': deltas, 'stage_accounting': accounting,
            'refit_diagonal': refit, 'deployment_savings_pct': 100 * (1 - come / anchor),
            'performance_by_arm': performance, 'drift_diagnostic_trigger': forget > 1.0,
            'gates': gates, 'go': all(gates.values())}
    if adaptive:
        result['adaptive'] = _adaptive_report(root, population, pop_b, result)
    return result


def report(root, *, adaptive=False):
    return _report(Path(root), _population(), adaptive=adaptive)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--adaptive', action='store_true', help='Also score S0-5/6/7; original gates are unchanged')
    mode.add_argument('--ffn-source', type=Path, help='Compare only S0-8 with the pinned S0-1 directory')
    mode.add_argument('--stable-source', type=Path, help='Compare a single policy arm directory against S0-8')
    mode.add_argument('--refit-baseline', type=Path, help='Compare one S0-12–15 trajectory with S0-8')
    args = p.parse_args()
    if args.refit_baseline:
        result = refit_report(args.refit_baseline, args.root)
    elif args.stable_source:
        result = policy_report(args.stable_source, args.root)
    elif args.ffn_source:
        result = router_transfer_report(args.ffn_source, args.root / 'S0-8')
    else:
        result = report(args.root, adaptive=args.adaptive)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
