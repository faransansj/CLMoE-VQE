"""Pair native validation predictions by question across deployed router stages (CPU only)."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import NamedTuple

from scripts.stage0_come import scoring as s


class _Prediction(NamedTuple):
    answer: str
    wups: float
    ids: list
    weights: list
    ridge: float


def _outcome(old, new):
    delta = new.wups - old.wups
    return dict(pairs=1, answer_changed=int(old.answer != new.answer), old_better=int(delta < 0),
                new_better=int(delta > 0), tied=int(delta == 0), old=old.wups, new=new.wups,
                gain=max(0., delta), loss=min(0., delta))


def _scores(counts):
    scale = 100. / counts['pairs']
    return dict(pairs=counts['pairs'], answer_changed=counts['answer_changed'], old_better=counts['old_better'],
                new_better=counts['new_better'], tied=counts['tied'], old_wups_pct=counts['old'] * scale,
                new_wups_pct=counts['new'] * scale, positive_wups_pp=counts['gain'] * scale,
                negative_wups_pp=counts['loss'] * scale, net_wups_pp=(counts['gain'] + counts['loss']) * scale,
                oracle_wups_pct=(counts['old'] + counts['gain']) * scale)


# Descriptive bins only, on the old deployed top-2 conditional margin; never apply to the one-expert stage.
_MARGIN_BINS = ('[0,0.25)', '[0.25,0.5)', '[0.5,0.75)', '[0.75,1]')


class _Transitions:
    def __init__(self):
        self.total = Counter()
        self.edges = defaultdict(Counter)
        self.switch = defaultdict(Counter)
        self.margins = defaultdict(Counter)
        self.mass_shift = Counter()

    def add(self, old, new):
        outcome = _outcome(old, new)
        self.total.update(outcome)
        a, b = old.ids[0], new.ids[0]
        self.edges[f'{a}->{b}'].update(outcome)
        group = 'switched' if a != b else 'stayed'
        self.switch[group].update(outcome)
        if len(old.ids) == 2:
            margin = old.weights[0] - old.weights[1]
            bucket = self.margins[_MARGIN_BINS[min(int(margin * 4), 3)]]
            bucket['pairs'] += 1
            bucket['switches'] += a != b
            self.switch[group]['margin_sum'] += margin
            self.switch[group]['margin_n'] += 1

        # Compare signed mass on the union of expert IDs, not top-k slots. Missing expert = zero.
        shift = dict(zip(new.ids, new.weights))
        for expert, weight in zip(old.ids, old.weights):
            shift[expert] = shift.get(expert, 0.) - weight
        self.mass_shift.update(shift)
        tv = .5 * math.fsum(map(abs, shift.values()))
        self.total['tv'] += tv
        self.total['weight_changed'] += tv != 0
        self.total['support_changed'] += old.ids != new.ids and set(old.ids) != set(new.ids)
        self.total['ridge_shift'] += abs(new.ridge - old.ridge)

    def merge(self, other):
        self.total.update(other.total)
        self.mass_shift.update(other.mass_shift)
        for target, source in ((self.edges, other.edges), (self.switch, other.switch), (self.margins, other.margins)):
            for key, counts in source.items():
                target[key].update(counts)

    def report(self):
        n = self.total['pairs']
        return dict(**_scores(self.total), top1_switches=self.switch.get('switched', {}).get('pairs', 0),
                    top1_transitions={edge: _scores(counts) for edge, counts in sorted(self.edges.items())},
                    by_top1_change={g: dict(**_scores(c), old_top2_pairs=c['margin_n'],
                                            mean_old_top2_margin=c['margin_sum'] / c['margin_n'] if c['margin_n'] else None)
                                    for g, c in self.switch.items()},
                    old_top2_margin_bins={b: dict(pairs=c['pairs'], switches=c['switches'],
                                                  switch_rate=c['switches'] / c['pairs'])
                                          for b, c in sorted(self.margins.items())},
                    topk_support_changed=self.total['support_changed'], topk_weights_changed=self.total['weight_changed'],
                    mean_routing_tv=self.total['tv'] / n,
                    mean_weight_shift_by_expert={str(i): v / n for i, v in sorted(self.mass_shift.items())},
                    mean_abs_ridge_weight_shift=self.total['ridge_shift'] / n)


def analyze(path: Path) -> dict:
    """Score a full triangular post-training trajectory; the trace need not be in stage or ID order."""
    population = s._population()
    evidence, cells, predictions = {}, defaultdict(dict), defaultdict(dict)
    for row in s._jsonl(path, evidence):
        stage, task = row['stage'], row['task']
        if (stage not in s.TASKS or task not in s.TASKS[:s.TASKS.index(stage) + 1]
                or row['phase'] != 'post' or row['tau'] is not None):
            raise ValueError(f'Unexpected prediction cell: {stage}/{task}/{row["phase"]}')
        s._add(cells[stage, task], row)
        s._validate_route(row, s.TASKS.index(stage) + 1)
        weights = row['expert_weights']
        if weights[0] < weights[-1]:
            raise ValueError(f'Unranked deployed top-2 weights: {stage}/{row["question_id"]}')
        predictions[stage, task][row['question_id']] = _Prediction(row['answer'], row['wups'], row['expert_ids'],
                                                                    weights, row['ridge_weight'])
    # _panel checks exact native IDs, including every intermediate stage/task, before we join pairs.
    panel = s._panel(cells, population)
    del cells
    metrics = {k: panel[k] for k in ('AP8', 'AP7_minus_DB', 'max_Forget', 'BWT', 'acquisition')}
    steps, across_by_task, across = {}, defaultdict(_Transitions), _Transitions()
    for i, (prev, stage) in enumerate(zip(s.TASKS, s.TASKS[1:]), 1):
        by_task, pooled = {}, _Transitions()
        for task in s.TASKS[:i]:
            stats = _Transitions()
            new = predictions[stage, task]
            for qid, old in predictions[prev, task].items():
                stats.add(old, new[qid])
            by_task[task] = stats.report()
            across_by_task[task].merge(stats)
            pooled.merge(stats)
        steps[f'{prev}->{stage}'] = dict(by_task=by_task, pooled=pooled.report())
        across.merge(pooled)

    endpoints, total = {}, Counter()
    for task in s.TASKS:
        counts = Counter()
        final = predictions[s.TASKS[-1], task]
        for qid, old in predictions[task, task].items():
            counts.update(_outcome(old, final[qid]))
        endpoints[task] = _scores(counts)
        total.update(counts)
    macro = {k: s._mean([endpoints[t][k] for t in s.TASKS])
             for k in ('old_wups_pct', 'new_wups_pct', 'positive_wups_pp', 'negative_wups_pp', 'net_wups_pp',
                       'oracle_wups_pct')}
    return dict(metrics=metrics, prediction_sha256=evidence[f'{path.parent.name}/{path.name}'],
                adjacent_steps=steps, adjacent_all=dict(by_task={t: v.report() for t, v in across_by_task.items()},
                                                        pooled=across.report()),
                acquisition_to_final=dict(by_task=endpoints, pooled=_scores(total), macro_all_8=macro),
                interpretation=('Adjacent pools weight each retained question-stage pair once; endpoint pools weight each '
                                'question once. Endpoint macro weights all eight task types equally, including CH paired '
                                'with itself. Positive and signed negative contributions use all pairs in each group. '
                                'Top-1 uses the first logged expert on ties; margin is conditional on the deployed '
                                'top-2 weights, unavailable at the one-expert stage. These are paired deployed path '
                                'outcomes, not a causal expert utility signal. The better-path oracle uses validation '
                                'WUPS after observing both answers and is not deployable.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.trace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
