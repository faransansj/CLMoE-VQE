"""Audit locked region-gain decisions against the pinned region-OT validation trace."""
from collections import Counter
import math
from pathlib import Path

from scripts.stage0_come import region_analysis, scoring as s

BASELINE_SHA256 = '6b61bbc4549adf45cf5be6d5c58b170312910bdf9e4aaba646460739caf8f18e'
BASE = 'region-ot'
ARMS = ('gain', 'gain-budget')
ACTIONS = ('original', 'hard-first', 'equal', 'hard-second')


def _key(row):
    return row['stage'], row['task'], row['question_id']


def _numeric_four(values):
    return (isinstance(values, list) and len(values) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in values))


def _audit(base, gain, budget, actions):
    key = _key(base)
    if any(_key(row) != key for row in (gain, budget, actions)):
        raise ValueError(f'Misaligned prediction/action order at {key}')
    answers, scores, gains, choices = (actions[k] for k in ('answers', 'scores', 'gains', 'choices'))
    if (not isinstance(answers, list) or len(answers) != 4 or not all(isinstance(a, str) for a in answers)
            or not _numeric_four(scores) or not all(0 <= x <= 1 for x in scores)
            or not _numeric_four(gains) or gains[0] != 0
            or not isinstance(choices, list) or len(choices) != 2
            or not all(type(i) is int and 0 <= i < 4 for i in choices)):
        raise ValueError(f'Invalid action record at {key}')
    if choices[1] not in (0, choices[0]):
        raise ValueError(f'Budget may only veto the chosen action at {key}')
    if choices[0] and gains[choices[0]] <= 0:
        raise ValueError(f'Nonpositive gain chosen at {key}')
    if any(a == b and x != y for i, (a, x) in enumerate(zip(answers, scores))
           for b, y in zip(answers[:i], scores[:i])):
        raise ValueError(f'Inconsistent WUPS for identical candidate answers at {key}')
    ids = base['expert_ids']
    if key[0] == s.TASKS[0] and (base != gain or base != budget or len(set(answers)) != 1
                                or any(choices) or any(gains)):
        raise ValueError(f'First stage must be identical at {key}')
    if len(ids) == 2:
        first, second = base['expert_weights']
        eligible = [0, *([1] if second else []), *([2] if first != second else []), 3]
        if choices[0] != max(eligible, key=gains.__getitem__):
            raise ValueError(f'Choice differs from the highest eligible predicted gain at {key}')
    for row, choice in ((base, 0), (gain, choices[0]), (budget, choices[1])):
        if row['answer'] != answers[choice] or not math.isclose(row['wups'], scores[choice], rel_tol=0, abs_tol=1e-7):
            raise ValueError(f'Selected answer/WUPS mismatch at {key}')
        ids_expected = ids[::-1] if choice == 3 else ids
        weights = base['expert_weights'] if not choice or len(ids) == 1 else ([.5, .5] if choice == 2 else [1., 0.])
        if (row['expert_ids'] != ids_expected or row['expert_weights'] != weights
                or row['ridge_weight'] != base['ridge_weight']):
            raise ValueError(f'Selected path mismatch at {key}')


def _record(c, choice, forecast, delta):
    c[choice] += 1
    c['n'] += 1
    c['wins'] += delta > 0
    c['losses'] += delta < 0
    c['positive'] += max(delta, 0.)
    c['negative'] += min(delta, 0.)
    c['forecast'] += forecast
    c['abs_error'] += abs(forecast - delta)


def _summary(c):
    scale = 100 / c['n']
    return dict(rows=c['n'], choices={name: c[i] for i, name in enumerate(ACTIONS)},
                improved=c['wins'], worsened=c['losses'], tied=c['n'] - c['wins'] - c['losses'],
                positive_wups_pp=c['positive'] * scale, negative_wups_pp=c['negative'] * scale,
                forecast_gain_pp=c['forecast'] * scale, actual_gain_pp=(c['positive'] + c['negative']) * scale,
                mean_absolute_forecast_error_pp=c['abs_error'] * scale)


def compare(root: Path, baseline: Path) -> dict:
    """Describe a fixed seed-10 exploration; never use candidate WUPS to choose an action."""
    paths = {BASE: baseline / 'predictions.jsonl', **{a: root / a / 'predictions.jsonl' for a in ARMS}}
    metrics, endpoints, hashes = {}, {}, {}
    for arm, path in paths.items():
        analysis = region_analysis.analyze(path)
        hashes[arm] = analysis['prediction_sha256']
        if arm == BASE and hashes[arm] != BASELINE_SHA256:
            raise ValueError('Region-OT baseline SHA256 mismatch')
        metrics[arm] = analysis['metrics']
        endpoints[arm] = analysis['acquisition_to_final']
    final = {arm: {t: Counter() for t in s.TASKS} for arm in ARMS}
    oracle_sums = Counter()
    action_receipt = {}
    streams = [s._jsonl(p) for p in paths.values()]
    for base, gain, budget, action in zip(*streams, s._jsonl(root / 'actions.jsonl', action_receipt), strict=True):
        _audit(base, gain, budget, action)
        if base['stage'] != s.TASKS[-1]:
            continue
        task, scores = base['task'], action['scores']
        oracle_sums[task] += max(scores)
        for arm, choice, row in zip(ARMS, action['choices'], (gain, budget)):
            _record(final[arm][task], choice, action['gains'][choice], row['wups'] - base['wups'])
    hashes['actions'] = next(iter(action_receipt.values()))
    final_report = {}
    for arm, tasks in final.items():
        total = Counter()
        for c in tasks.values():
            total.update(c)  # Counter addition would discard signed losses.
        final_report[arm] = dict(by_task={t: _summary(c) for t, c in tasks.items()}, total=_summary(total))
    by_task = {t: 100 * oracle_sums[t] / final[ARMS[0]][t]['n'] for t in s.TASKS}
    oracle = {'AP8': s._mean(by_task.values()), 'AP7_minus_DB': s._mean([v for t, v in by_task.items() if t != 'DB'])}
    def delta(a, b):
        return {k: metrics[a][k] - metrics[b][k] for k in metrics[a]}
    vs_base = {a: delta(a, BASE) for a in ARMS}
    return dict(metrics=metrics, delta_vs_region_ot=vs_base, budget_minus_gain=delta('gain-budget', 'gain'),
                action_order=list(ACTIONS), final=final_report, acquisition_to_final=endpoints,
                final_matched_oracle=dict(by_task_wups_pct=by_task, metrics=oracle,
                    potential_macro_gain_pp={k: v - metrics[BASE][k] for k, v in oracle.items()},
                    realized_macro_gain_pp={a: {k: vs_base[a][k] for k in oracle} for a in ARMS}),
                exploration_only=dict(criterion='Both AP8 and AP7-minus-DB improve by >=1 pp over region-ot; max_Forget <0.5 pp.',
                    meets={a: min(vs_base[a][k] for k in oracle) >= 1 and metrics[a]['max_Forget'] < .5 for a in ARMS}),
                sha256=hashes,
                interpretation='Final totals weight questions equally; AP metrics weight tasks equally. Final forecasts and realized gains compare locked choices to original paths. Oracle scores use validation labels only after choices are locked and are not deployable.')
