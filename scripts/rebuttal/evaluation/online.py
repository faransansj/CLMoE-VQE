"""One ascending checkpoint trajectory, one causal lock per prefix. No test-grid search."""
import gzip
import json
from pathlib import Path

from bank import Grid, RULES, csv_rows, inputs, line, read, require, rule_values, save, score, sha


def freeze_task(bank, task, loader, split):
    from decode import paired_batch
    raw = []
    for batch in loader:
        # The model sees neither sample/task IDs, labels, ground truth, nor partition metadata.
        t = bank.trainer
        decisions = paired_batch(t.model, t.bank, t.router, inputs(batch))
        ids = batch['question_ids']
        require(len(decisions) == len(ids), 'Incomplete native decisions')
        raw.extend([qid, *d] for qid, d in zip(ids, decisions))
    bank.check_ids([r[0] for r in raw], task, split)
    return raw


def select_stage(bank, i, checkpoint):
    prefix = bank.tasks[:i+1]; grid = Grid(bank.engine)
    val = bank.out/f'val-decisions-{i:02d}.jsonl.gz'
    for_task = []
    with gzip.open(val, 'xt', compresslevel=1) as f:
        for task, loader in bank.loaders(i, 'val'):
            raw = freeze_task(bank, task, loader, 'val')
            line(f, [task, None, raw]); for_task.append(task)
            grid.add(task, loader, raw, [bank.engine.checked(r) for r in raw])
    require(for_task == prefix, 'Validation must use precisely the stage prefix')
    rows, chosen = grid.finish(prefix)
    require(len(rows) == len(RULES) == 85, 'Wrong validation grid')
    path = bank.out/f'validation-selection-{i:02d}.json'
    save(path, dict(stage=i, split='val', tasks=prefix, n=grid.n, checkpoint_sha256=checkpoint,
                    val_trace_sha256=sha(val), grid=rows, chosen=chosen))
    return path


def compare(bank, pairs):
    from ours_core.metrics import ap_forget_bwt_max
    policies = ('online', 'retrospective', 'published_rule')
    matrices = {p:{} for p in policies}; curves = {p:[] for p in policies}; cells = []; summaries = []
    retro = read(pairs[-1][0])['chosen']
    for i, (choice, trace, trace_sha) in enumerate(pairs):
        stage = bank.tasks[i]; prefix = bank.tasks[:i+1]
        lock = read(choice)
        require(lock['tasks'] == prefix and lock['stage'] == i and lock['split'] == 'val' and sha(trace) == trace_sha,
                'Stage lock or test decisions changed')
        chosen = [lock['chosen'], retro, bank.rule]
        rules = [rule_values(r) for r in chosen]
        for p in policies:
            matrices[p][stage] = {}
        with gzip.open(trace, 'rt') as f, gzip.open(bank.out/f'predictions-{i:02d}.jsonl.gz', 'xt', compresslevel=1) as out:
            for task, loader in bank.loaders(i, 'test'):
                name, group, raw = json.loads(next(f)); require((name, group) == (task, None), 'Wrong test block')
                bank.check_ids([r[0] for r in raw], task, 'test')
                answers = {p:{} for p in policies}; calls = dict.fromkeys(policies, 0)
                for r in raw:
                    q = r[0]; checked = bank.engine.checked(r); pred = {}
                    for p, rule in zip(policies, rules):
                        expert, ans, called = bank.engine.decide(checked, *rule)
                        answers[p][q] = ans; calls[p] += called
                        pred[p] = dict(answer=ans, expert=expert, second_call=called)
                    line(out, dict(stage=i, task=task, question_id=q, predictions=pred))
                for p in policies:
                    v = score(loader, answers[p]); matrices[p][stage][task] = v
                    cells.append(dict(stage=i, stage_task=stage, task=task, policy=p, score=v, n=len(raw), second_calls=calls[p]))
            require(not f.read(1), 'Extra test block')
        for p, r in zip(policies, chosen):
            metrics = ap_forget_bwt_max(matrices[p], prefix)
            metrics['acquisition'] = sum(matrices[p][t][t] for t in prefix)/len(prefix)
            curves[p].append(metrics)
            summaries.append(dict(stage=i, stage_task=stage, policy=p, rule=r['rule'], **metrics))
        delta = {k:curves['online'][-1][k]-curves['retrospective'][-1][k] for k in curves['online'][-1]}
        summaries.append(dict(stage=i, stage_task=stage, policy='online-minus-retrospective', rule='', **delta))
    require(matrices['online'][bank.tasks[-1]] == matrices['retrospective'][bank.tasks[-1]], 'Final-stage policy must coincide')
    csv_rows(bank.out/'stage-metrics.csv', summaries); csv_rows(bank.out/'stage-scores.csv', cells)
    save(bank.out/'summary.json', dict(complete=True, phase='4a', **bank.meta, matrices=matrices, curves=curves,
         rows=summaries, retrospective_rule=retro, published_rule=bank.rule,
         stage_files=[dict(selection=p.name, selection_sha256=sha(p), test_trace=t.name, test_trace_sha256=h) for p,t,h in pairs]))


def run(bank):
    pairs = []
    # Load ascending: strict native bank restoration allows growth, not truncation. No test scores
    # are calculated until every validation choice has been committed. Never load a final bank for early fits.
    for i in range(len(bank.tasks)):
        checkpoint = bank.load(i)
        choice = select_stage(bank, i, checkpoint)
        trace = bank.out/f'test-decisions-{i:02d}.jsonl.gz'
        with gzip.open(trace, 'xt', compresslevel=1) as f:
            for task, loader in bank.loaders(i, 'test'):
                line(f, [task, None, freeze_task(bank, task, loader, 'test')])
        pairs.append((choice, trace, sha(trace)))
    compare(bank, pairs)
