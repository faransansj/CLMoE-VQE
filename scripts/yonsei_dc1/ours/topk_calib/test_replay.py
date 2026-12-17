"""Score frozen test traces with native evaluators; never use test scores to select `cal`."""
import gzip
import json
import math


VARIANTS = ('hard', 'sum', 'mean', 'cal', 'oracle2')


def _routing(stage):
    return {'n': 0, 'second_evaluated': 0, 'switched': 0, 'selected_counts': [0] * (stage + 1)}


def _score_loader(loader, records, prepared, target, engine, rule, routing, directions):
    """Keep rank-1/rank-2 answers as emitted, including switches to the same answer."""
    predictions = {v: {} for v in VARIANTS}
    for rec, decision in zip(records, prepared):
        q, first, answer, _, _, second, _, logp2, answer2, summed, _, _, _, _, mean, needs_mean = rec
        if q in predictions['hard']:
            raise ValueError(f'Duplicate test question ID: {q!r}')
        # The task-oracle diagnostic can request the runner only when the trace contains its answer.
        oracle_switch = first != target and second == target and logp2 is not None
        choices = (
            (first, answer, False),
            (summed, answer if summed == first else answer2, logp2 is not None),
            (mean, answer if mean == first else answer2, needs_mean),
            engine.decide(decision, *rule),
            (second, answer2, True) if oracle_switch else (first, answer, False),
        )
        for v, (expert, selected, needed) in zip(VARIANTS, choices):
            predictions[v][q] = selected
            counts = routing[v]
            counts['n'] += 1
            counts['second_evaluated'] += needed
            counts['selected_counts'][expert] += 1
            if expert != first:
                counts['switched'] += 1
                if directions is not None:
                    direction = 'to_correct' if expert == target else ('from_correct' if first == target else 'other_wrong')
                    directions[v][direction] += 1
                    directions[v]['same_answer'] += selected == answer
    values = {v: float(loader.evaluator.evaluate_raw(predictions[v])['overall']) for v in VARIANTS}
    if not all(map(math.isfinite, values.values())):
        raise ValueError('Nonfinite native test metric')
    return values


def replay_test(trainer, bank, bank_dir, chosen, engine, grid):
    from collect import metric_curve
    from run_bank import loader_groups, require

    cfg = bank['profile']
    tasks = cfg['tasks']
    labels = ('all', 'novel', 'seen') if cfg['has_composition'] else ('all',)
    rule = chosen['g'], chosen['lam'], chosen['tau']
    directions = {v: dict(to_correct=0, from_correct=0, other_wrong=0, same_answer=0) for v in VARIANTS}
    cells = {v: {'matrices': {s: {} for s in labels}, 'metrics': {}, 'curves': {}} for v in VARIANTS}

    require(len(bank['stages']) == len(tasks) and list(trainer.task_list) == tasks, 'Incomplete test trajectory')
    for stage, proof in enumerate(bank['stages']):
        stage_task = tasks[stage]
        final = stage == len(tasks) - 1
        require((proof['stage'], proof['task']) == (stage, stage_task), 'Test stage order differs')
        routing = {s: {v: _routing(stage) for v in VARIANTS} for s in labels}
        scores = {v: {s: {} for s in labels} for v in VARIANTS}
        weighted_seen = {v: {} for v in VARIANTS}
        with gzip.open(bank_dir / f'decisions-{stage:02d}.jsonl.gz', 'rt') as stream:
            for task, group, loader in loader_groups(trainer, stage):
                trace_task, trace_group, records = json.loads(next(stream))
                require((trace_task, trace_group) == (task, group), f'Decision stream order differs: {stage}/{task}/{group}')
                label = 'all' if group is None else ('novel' if group == cfg['fold'] else 'seen')
                prepared = [engine.checked(rec) for rec in records]
                final_all = final and label == 'all'
                values = _score_loader(loader, records, prepared, tasks.index(task), engine, rule,
                                       routing[label], directions if final_all else None)
                for v, value in values.items():
                    if label == 'seen':
                        w = weighted_seen[v].setdefault(task, [0., 0])
                        w[0] += value * len(records)
                        w[1] += len(records)
                    else:
                        scores[v][label][task] = value
                if final_all:
                    grid.add(task, loader, records, prepared)
            require(not stream.read(1), 'Extra test traces outside native evaluator')

        for v in VARIANTS:
            for task, (total, n) in weighted_seen[v].items():
                scores[v]['seen'][task] = round(total / n, 2)
            for label in labels:
                cells[v]['matrices'][label][stage_task] = scores[v][label]
            if final:
                cells[v]['routing_final'] = routing['all'][v]
        for v, reference in [('hard', 'hard'), ('sum', 'adaptive'), ('mean', 'mean')]:
            require(scores[v] == proof[reference], f'Native test scores differ: {stage}/{v}')
            for label in labels:
                expected = proof['routing'][reference][label]
                require(all(value == expected[k] for k, value in routing[label][v].items()),
                        f'Native test routing differs: {stage}/{v}/{label}')

    for cell in cells.values():
        for label, matrix in cell['matrices'].items():
            cell['metrics'][label], cell['curves'][label] = metric_curve(matrix, tasks, label, cfg['dataset'])

    # Optimistically fit to test only for the explicitly labeled bound, not a result.
    rows, best = grid.finish(tasks)
    test_best = {'rule': best['rule'], 'objective': best['objective'], 'top1_objective': rows[0]['objective']}
    return cells, directions, test_best
