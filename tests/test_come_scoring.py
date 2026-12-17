import hashlib
import json

import pytest

from scripts.stage0_come import answer_scoring, answer_study
from scripts.stage0_come import scoring as s


def _row(q, task, value, *, stage='CH', tau=None, phase='post'):
    return {'question_id': q, 'task': task, 'stage': stage, 'split': 'val',
            'answer': 'a generated answer', 'wups': value, 'tau': tau, 'phase': phase}


def test_private_generation_macro_is_not_pooled_and_rejects_cross_task_routes():
    population = {task: {task} for task in s.TASKS}
    population['CW'].add('second')
    rows = [dict(_row(q, t, float(t == 'CW'), stage=t, phase='individual'), expert_ids=i, exact=q == 'CW')
            for i, t in enumerate(s.TASKS) for q in sorted(population[t])]
    result = answer_scoring._individual(rows, population)
    assert result['macro'] == 12.5 and result['full_wups'] == 2 and result['exact'] == 1
    rows[-1]['expert_ids'] = 0
    with pytest.raises(ValueError, match='task-known'):
        answer_scoring._individual(rows, population)


def test_same_top_experts_with_changed_mixture_is_not_a_paired_adapter_comparison():
    old = dict(_row('q', 'CW', .1), expert_ids=[1, 0], expert_weights=[.7, .3], ridge_weight=.6)
    with pytest.raises(ValueError, match='Changed S0-8'):
        answer_scoring._match_route(old, dict(old, expert_weights=[.8, .2]))


def test_answer_interaction_and_promotion_require_individual_and_routed_improvements():
    reports = []
    for a, b, gains in [('S0-8R', 'S0-17', (0., 1.)), ('S0-16', 'S0-18', (2., 4.))]:
        report = dict(training={}, individual={}, routed={})
        for arm, gain in zip((a, b), gains):
            report['individual'][arm] = dict(macro=38. + (gain if arm != 'S0-16' else -1), exact=1, full_wups=1)
            report['routed'][arm] = dict(AP8=39. + gain, AP7_minus_DB=34. + gain, max_Forget=.2, BWT=0., acquisition=38.)
        report['routed']['S0-8'] = dict(report['routed'][a])
        reports.append(report)
    result = answer_scoring.factorial(reports)
    assert result['effects']['interaction']['AP8'] == 1.
    assert result['go'] == {'S0-16': False, 'S0-17': True, 'S0-18': True}


def test_entropy_uses_training_answer_multiplicity_and_normalized_rank_boundaries():
    from ours_vlt5.src.come_trainer import _answer_entropy
    rows = [{'answer': text} for text in (' Red  apple', 'red APPLE ', 'cat', 'cat')]
    assert _answer_entropy(rows) == pytest.approx(.5)
    assert answer_study.task_rank(_answer_entropy(rows[:2])) == 4
    assert answer_study.task_rank(1/3) == 8
    assert answer_study.task_rank(2/3) == 12
    assert answer_study.task_rank(_answer_entropy(rows[1:3])) == 12


def test_different_last_block_weight_rejects_otherwise_identical_router():
    old = dict(_row('q', 'CW', .1), block_ids=[[0, 1]]*24, block_weights=[[.8, .2]]*24, ridge_weight=.5)
    changed = dict(old, block_weights=old['block_weights'][:-1] + [[.75, .25]])
    with pytest.raises(ValueError, match='learned S0-14'):
        answer_study._match_layers(old, changed)


def test_final_tau_uses_macro_wups_not_micro_and_is_locked_before_b():
    population = s._population()
    # Largest task wins the micro objective at .1; the other seven select .2 by AP8.
    def grid():
        for tau in s.TAUS:
            for task, ids in population.items():
                for q in ids:
                    if int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 == 0:
                        value = float(task == 'CW') if tau == .1 else .25 if tau in (.2, .3) else 0.
                        yield _row(q, task, value, tau=tau)

    assert s.select_tau(grid()) == .2  # earlier tau wins exact ties
    b = next(q for q in population['CW'] if s.half(q) == 'B')
    with pytest.raises(ValueError, match='half A'):
        s.select_tau([_row(b, 'CW', 1., tau=.1)])
    truncated = grid()
    next(truncated)
    with pytest.raises(ValueError, match='question IDs'):
        s.select_tau(truncated)


def _write(path, records):
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))


def _small_run(root):
    # One unique ID per task per half; use the actual gate IDs, not an alternate split.
    pop = {t: {next(q for q in ids if s.half(q) == h) for h in 'AB'} for t, ids in s._population().items()}
    for arm in s.ARMS:
        (root / arm).mkdir()
        rows, stages = [], []
        for i, stage in enumerate(s.TASKS):
            if arm != 'S0-4':
                is_come = arm == 'S0-3'
                merge = {'layer': {'s': -.1 if i else 0., 'alpha': .08 if i else 1., 'projected': i > 0}} if is_come else {}
                stages.append({'stage': stage, 'train_updates': 3, 'refit_updates': int(is_come and i > 0),
                               'deployed_parameters': s.COME_PARAMETERS if is_come else s.ANCHOR_PARAMETERS, 'merge': merge})
                if is_come and stage == 'CH':
                    native, visual = 220_000_000, 1_581_312
                    stages[-1]['deployment'] = dict(native_parameters=native, visual_parameters=visual,
                                                    total_parameters=native - visual + s.COME_PARAMETERS,
                                                    extra_parameters=s.COME_PARAMETERS, buffer_bytes=0, folded_linears=96)
            for task in s.TASKS[:i + 1]:
                for q in pop[task]:
                    a = s.half(q) == 'A'
                    base = .4 if a else .6
                    if arm == 'S0-4':
                        if a and stage == 'CH':
                            rows.extend(_row(q, task, float(tau == .3), tau=tau) for tau in s.TAUS)
                        if not a:
                            rows.append(_row(q, task, .46 if task == 'DB' else .62, stage=stage, tau=.3))
                    else:
                        value = base
                        if arm == 'S0-3':
                            value += .16 if task == 'DB' else .14 if (stage, task) == ('DL', 'CW') else 0.
                            if i and task == stage:
                                rows.append(_row(q, task, value - .03, stage=stage, phase='pre_refit'))
                        rows.append(_row(q, task, value, stage=stage))
        _write(root / arm / 'predictions.jsonl', rows)
        if stages:
            _write(root / arm / 'stages.jsonl', stages)
    return pop


def test_end_to_end_matched_decision_and_refit_diagnostics(tmp_path):
    r = s._report(tmp_path, _small_run(tmp_path))
    assert r['selection']['tau'] == .3
    # Neither arm improves BOTH metrics: do not cherry-pick a metric from each.
    assert r['deltas']['S0-3_minus_S0-0_full'] == pytest.approx({'AP8': 2., 'AP7_minus_DB': 0.})
    assert r['deltas']['S0-4_minus_S0-0_B'] == pytest.approx({'AP8': 0., 'AP7_minus_DB': 2.})
    assert r['deltas']['S0-4_minus_S0-3_B'] == pytest.approx({'AP8': -2., 'AP7_minus_DB': 2.})
    assert r['gates'] == {'performance': False, 'forgetting': False, 'efficiency': True}
    assert not r['go'] and r['drift_diagnostic_trigger']
    # A temporary midstream peak changes max-forgetting without changing final-diagonal BWT.
    assert r['full']['S0-3']['max_Forget'] == pytest.approx(2.)
    assert r['full']['S0-3']['BWT'] == pytest.approx(0.)
    assert r['refit_diagonal']['DO'] == pytest.approx({'pre': 47., 'post': 50., 'change': 3.})
    assert r['full']['S0-3']['task_BWT']['DO'] == pytest.approx(0.)
    assert r['stage_accounting']['S0-3']['DO']['projected_count'] == 1


@pytest.mark.parametrize('corruption,expected', [('mismatched ID', 'question IDs'), ('changed tau', 'tau selected'),
                                                 ('test score', 'native val'), ('duplicate', 'duplicate')])
def test_report_rejects_unpaired_or_unsealed_evidence(tmp_path, corruption, expected):
    pop = _small_run(tmp_path)
    path = tmp_path / ('S0-3' if corruption == 'mismatched ID' else 'S0-4') / 'predictions.jsonl'
    rows = list(s._jsonl(path))
    row = next(r for r in rows if r['phase'] == 'pre_refit') if corruption == 'mismatched ID' else rows[0]
    if corruption == 'mismatched ID':
        row['question_id'] = 'not-in-paired-diagonal'
    elif corruption == 'changed tau':
        row['tau'] = .1
    elif corruption == 'test score':
        row['split'] = 'test'
    else:
        rows.append(row)
    _write(path, rows)
    with pytest.raises(ValueError, match=expected):
        s._report(tmp_path, pop)


@pytest.mark.parametrize('peak,go', [(False, True), (True, False)])
def test_performance_threshold_inclusive_forgetting_strict(tmp_path, peak, go):
    pop = _small_run(tmp_path)
    path = tmp_path / 'S0-3' / 'predictions.jsonl'
    rows = list(s._jsonl(path))
    for r in rows:
        # Final and diagonal = 51 (anchor = 50), with optional +3.5 CW peak
        # at DL. Protocol A averages that peak over 7 old tasks: exactly 0.5.
        r['wups'] = .545 if peak and (r['stage'], r['task']) == ('DL', 'CW') else .51
    _write(path, rows)
    result = s._report(tmp_path, pop)
    assert result['performance_by_arm'] == {'S0-3': True, 'S0-4': False}
    assert result['go'] is go


def test_report_refuses_efficiency_claim_from_formula_without_matching_deployment(tmp_path):
    pop = _small_run(tmp_path)
    path = tmp_path / 'S0-3' / 'stages.jsonl'
    rows = list(s._jsonl(path))
    rows[-1]['deployment']['total_parameters'] += 589_824
    _write(path, rows)
    with pytest.raises(ValueError, match='deployment measurement'):
        s._report(tmp_path, pop)


def _adaptive_run(root):
    population = _small_run(root)
    for n, arm in enumerate(s.ADAPTIVE_ARMS):
        folder = root / arm
        folder.mkdir()
        stages = list(s._jsonl(root / 'S0-3' / 'stages.jsonl'))
        for receipt in stages:
            receipt.update(utility_updates=receipt['refit_updates'], adaptive_parameters=361737,
                           stability_weight=float(arm == 'S0-7'))
        _write(folder / 'stages.jsonl', stages)
        rows = list(s._jsonl(root / 'S0-3' / 'predictions.jsonl'))
        for row in rows:
            only_one = row['stage'] == 'CW'
            row.update(expert_ids=[0] if only_one else [0, 1], expert_weights=[1.] if only_one else [.8, .2],
                       ridge_weight=.3, wups=.51 + .01 * n)
            if arm == 'S0-6' and (row['stage'], row['task']) == ('DL', 'CW'):
                row['wups'] = .56  # Old-task peak; good final scores do not erase forgetting.
            if arm == 'S0-7' and row['task'] != 'DB':
                row['wups'] = .50
        _write(folder / 'predictions.jsonl', rows)
    return population


def test_adaptive_analysis_is_matched_and_independent_of_original_gates(tmp_path):
    pop = _adaptive_run(tmp_path)
    result = s._report(tmp_path, pop, adaptive=True)
    analysis = result.pop('adaptive')
    assert result == s._report(tmp_path, pop)
    assert not result['go']
    assert analysis['exploratory_by_arm'] == {'S0-5': True, 'S0-6': False, 'S0-7': False}
    deltas = analysis['deltas']
    for contrast, ap8, ap7 in [('S0-5_minus_S0-3_full', -1., 1.), ('S0-5_minus_S0-0_full', 1., 1.),
                               ('S0-5_minus_S0-4_B', -9., -11.), ('S0-5_minus_S0-0_B', -9., -9.),
                               ('S0-6_minus_S0-5_full', 1., 1.), ('S0-7_minus_S0-6_full', -1.625, -2.)]:
        assert deltas[contrast] == pytest.approx({'AP8': ap8, 'AP7_minus_DB': ap7})
    for arm in s.ADAPTIVE_ARMS:
        assert analysis['deployment'][arm]['total_extra_parameters'] == s.COME_PARAMETERS + 361737
        for file in ('stages.jsonl', 'predictions.jsonl'):
            key = f'{arm}/{file}'
            assert analysis['evidence_sha256'][key] == hashlib.sha256((tmp_path / key).read_bytes()).hexdigest()


@pytest.mark.parametrize('change', [
    {'expert_ids': [0, 0]}, {'expert_ids': [0, 2]}, {'expert_ids': [False, 1]},
    {'expert_weights': [1.]}, {'expert_weights': [.7, .4]}, {'expert_weights': [-.1, 1.1]},
    {'ridge_weight': None}, {'ridge_weight': float('nan')}, {'expert_ids': None},
])
def test_adaptive_routes_checked_even_on_pre_refit_rows(change):
    row = dict(_row('q', 'TN', .6, stage='TN', phase='pre_refit'),
               expert_ids=[0, 1], expert_weights=[.7, .3], ridge_weight=1.)
    row.update(change)
    with pytest.raises(ValueError, match='adaptive route'):
        s._hard_cells([row], 'S0-6')


@pytest.mark.parametrize('missing', ['utility_updates', 'adaptive_parameters', 'stability_weight', 'pre_refit'])
def test_adaptive_score_requires_refit_and_accounting_traces(tmp_path, missing):
    pop = _adaptive_run(tmp_path)
    folder = tmp_path / 'S0-7'
    if missing == 'pre_refit':
        path = folder / 'predictions.jsonl'
        rows = [row for row in s._jsonl(path) if row['phase'] != missing]
    else:
        path = folder / 'stages.jsonl'
        rows = list(s._jsonl(path))
        del rows[1][missing]
    _write(path, rows)
    with pytest.raises(ValueError, match='question IDs|adaptive accounting'):
        s._report(tmp_path, pop, adaptive=True)
