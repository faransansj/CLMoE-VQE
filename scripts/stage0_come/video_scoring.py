"""Offline, paired NExT-QA video diagnostics against the sealed S0-21 trajectory."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random

from scripts.stage0_come import scoring as s


CONDITIONS = ('baseline', *(f'V{i}-{route}' for i in range(1, 5) for route in ('fixed', 'reroute')),
              *(f'V5-{site}' for site in ('visual', 'encoder', 'decoder', 'cross', 'ffn', 'head', 'lora', 'backbone')))
PREDICTIONS_SHA256 = '9cb1adc19506063234da95848c8ea590bfac85005f1806d48aca9ad0a5bf4385'
METRICS = ('AP8', 'AP7_minus_DB', 'acquisition', 'BWT', 'max_Forget')
TOL = 1e-6


def _normalize(answer):
    return ' '.join(str(answer).casefold().split())


def _annotations(path):
    annotations = {t: {} for t in s.TASKS}
    videos = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            task, video = row['type'], row['video']
            # The annotation pool also covers types outside the native eight Partition_Q tasks.
            if task not in annotations:
                continue
            q = f"{video}_{row['qid']}"
            if q in videos or not video or not row['qid'] or row['answer'] is None:
                raise ValueError(f'Invalid or duplicate validation annotation: {q}/{task}')
            videos[q] = video
            annotations[task][q] = _normalize(row['answer'])
    return annotations, videos


def _donors(videos):
    # Independent check of the inference protocol: a single seeded cycle over unique videos, not questions.
    ids = sorted(set(videos))
    if len(ids) < 2:
        raise ValueError('Video replacement requires at least two distinct validation videos')
    random.Random(10).shuffle(ids)
    return {video: ids[(i + 1) % len(ids)] for i, video in enumerate(ids)}


def _record_final(counts, row, old):
    counts['n'] += 1
    counts['exact'] += row['exact']
    if row is old:
        return
    counts['changed'] += row['answer'] != old['answer']
    counts['gains'] += row['exact'] and not old['exact']
    counts['losses'] += old['exact'] and not row['exact']
    ids, weights = row['expert_ids'], row['expert_weights']
    counts['top1'] += ids[0] != old['expert_ids'][0]
    # Compare distributions on expert IDs, not weights at matching top-k positions.
    if ids != old['expert_ids'] or weights != old['expert_weights']:
        shifts = dict(zip(ids, weights))
        for expert, mass in zip(old['expert_ids'], old['expert_weights']):
            shifts[expert] = shifts.get(expert, 0.) - mass
        counts['tv'] += .5 * math.fsum(map(abs, shifts.values()))
    counts['ridge'] += abs(row['ridge_weight'] - old['ridge_weight'])


def _final(counts, wups_pct):
    n = counts['n']
    return dict(questions=n, wups_pct=wups_pct, exact_pct=100 * counts['exact'] / n,
                changed_answer_pct=100 * counts['changed'] / n, changed_top1_pct=100 * counts['top1'] / n,
                mean_routing_tv=counts['tv'] / n, mean_abs_ridge_weight_shift=counts['ridge'] / n,
                exact_gains=counts['gains'], exact_losses=counts['losses'])


def _summary(cells, population, counts, rows, sha):
    panel = s._panel(cells, population)
    matrix = panel['matrix']
    last = s.TASKS[-1]
    total = Counter()
    by_task = {}
    for i, t in enumerate(s.TASKS):
        total.update(counts[t])
        wups = matrix[last][t]
        by_task[t] = dict(**_final(counts[t], wups), acquisition=matrix[t][t],
                          BWT=panel['task_BWT'].get(t),
                          max_Forget=max(matrix[stage][t] for stage in s.TASKS[i:-1]) - wups if t != last else None)
    micro = math.fsum(w for t in s.TASKS for w in cells[last, t].values()) / total['n'] * 100
    return dict(prediction_sha256=sha, rows=rows, **panel, final=_final(total, micro), by_task=by_task)


def _source(path, annotations, population):
    evidence = {}
    rows = list(s._jsonl(path, evidence))
    sha = evidence[f'{path.parent.name}/{path.name}']
    if sha != PREDICTIONS_SHA256:
        raise ValueError('Wrong S0-21 predictions SHA-256')
    cells, counts = defaultdict(dict), defaultdict(Counter)
    for row in rows:
        stage, task, q = row['stage'], row['task'], row['question_id']
        n = s.TASKS.index(stage) + 1
        if task not in s.TASKS[:n] or q not in annotations[task] or row['phase'] != 'post' or row['tau'] is not None:
            raise ValueError(f'Source cell does not match post-validation annotation: {stage}/{task}/{q}')
        s._add(cells[stage, task], row)
        s._validate_route(row, n)
        row['exact'] = _normalize(row['answer']) == annotations[task][q]
        if stage == s.TASKS[-1]:
            _record_final(counts[task], row, row)
    return rows, _summary(cells, population, counts, len(rows), sha)


def _condition(path, name, source_rows, source, annotations, population, videos, donors):
    reroute = name.endswith('-reroute')
    swap = name.startswith('V2-')
    evidence = {}
    cells, counts = defaultdict(dict), defaultdict(Counter)
    for old, row in zip(source_rows, s._jsonl(path, evidence), strict=True):
        if any(row[k] != old[k] for k in ('question_id', 'stage', 'task', 'phase', 'split', 'tau')):
            raise ValueError(f'{name}: wrong evaluation stream at {old["stage"]}/{old["question_id"]}')
        stage, task, q = row['stage'], row['task'], row['question_id']
        video = videos[q]
        if row['video_id'] != (donors[video] if swap else video):
            raise ValueError(f'{name}: wrong source video at {stage}/{q}')
        s._add(cells[stage, task], row)
        exact = _normalize(row['answer']) == annotations[task][q]
        if row['exact'] is not exact:
            raise ValueError(f'{name}: incorrect native exact flag at {stage}/{q}')
        s._validate_route(row, s.TASKS.index(stage) + 1)
        weights = row['expert_weights']
        if weights[-1] - weights[0] > TOL:
            raise ValueError(f'{name}: top-1 expert does not have the largest weight at {stage}/{q}')
        if (not reroute and (old['expert_ids'] != row['expert_ids'] or
                abs(row['ridge_weight'] - old['ridge_weight']) > TOL or
                any(abs(a - b) > TOL for a, b in zip(row['expert_weights'], old['expert_weights'])))):
            raise ValueError(f'{name}: changed fixed route at {stage}/{q}')
        if name == 'baseline' and row['answer'] != old['answer']:
            raise ValueError(f'Baseline failed to reproduce raw answer at {stage}/{q}')
        if row['answer'] == old['answer'] and row['wups'] != old['wups']:
            raise ValueError(f'{name}: changed WUPS for identical answer at {stage}/{q}')
        if stage == s.TASKS[-1]:
            _record_final(counts[task], row, old)
    result = _summary(cells, population, counts, len(source_rows), evidence[f'{path.parent.name}/{path.name}'])
    delta = {k: result[k] - source[k] for k in METRICS}
    delta['matrix'] = {st: {t: w - source['matrix'][st][t] for t, w in scores.items()}
                       for st, scores in result['matrix'].items()}
    delta['final'] = {k: result['final'][k] - source['final'][k] for k in ('wups_pct', 'exact_pct')}
    result['delta_vs_source'] = delta
    for t, stats in result['by_task'].items():
        stats['delta_vs_source'] = {k: stats[k] - source['by_task'][t][k] if stats[k] is not None else None
                                    for k in ('wups_pct', 'exact_pct', 'acquisition', 'BWT', 'max_Forget')}
    return result


def comparison(root, source, val, condition=None):
    """Score one or all conditions. Every paired statistic refers to the same S0-21 row."""
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f'Unknown video condition: {condition}')
    annotations, videos = _annotations(Path(val))
    population = {t: answers.keys() for t, answers in annotations.items()}
    rows, baseline = _source(Path(source) / 'predictions.jsonl', annotations, population)
    names = CONDITIONS if condition is None else (condition,)
    donors = _donors(videos.values()) if any(c.startswith('V2-') for c in names) else {}
    results = {c: _condition(Path(root) / c / 'predictions.jsonl', c, rows, baseline, annotations, population,
                             videos, donors) for c in names}
    return dict(dataset='nextqa-standard', split='val', seed=10, source=baseline, conditions=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('root', 'source', 'val', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--condition', choices=CONDITIONS)
    args = parser.parse_args()
    result = comparison(args.root, args.source, args.val, args.condition)
    with args.output.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
