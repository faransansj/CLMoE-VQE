"""Separate task-known generation from deployment with the original S0-8 routes."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from scripts.stage0_come import scoring as s


def _individual(rows, population):
    cells = defaultdict(dict)
    exact = full = 0
    for row in rows:
        task = row['task']
        if (row['stage'] != task or row['phase'] != 'individual' or row['tau'] is not None
                or row['expert_ids'] != s.TASKS.index(task) or type(row['exact']) is not bool):
            raise ValueError('Expected one task-known answer from the newly acquired expert')
        s._add(cells[task], row)
        exact += row['exact']
        full += row['wups'] == 1.
    scores = {t: s._percent(cells[t], population[t]) for t in s.TASKS}
    return dict(by_task=scores, macro=s._mean(scores.values()), exact=exact, full_wups=full,
                questions=sum(map(len, cells.values())))


def _match_route(old, row):
    s._validate_route(row, s.TASKS.index(row['stage']) + 1)
    if (any(old[k] != row[k] for k in ('stage', 'task', 'phase', 'tau', 'question_id', 'expert_ids'))
            or not math.isclose(old['ridge_weight'], row['ridge_weight'], abs_tol=1e-6)
            or any(not math.isclose(a, b, abs_tol=1e-6) for a, b in
                   zip(old['expert_weights'], row['expert_weights'], strict=True))):
        raise ValueError(f'Changed S0-8 routing or question: {row["question_id"]}')


def _training(root, pair, reference, routers, evidence):
    mean = s.ANSWER_PAIRS[pair]
    setup = json.loads((root / pair / 'setup.json').read_text())
    companion = json.loads((root / mean / 'setup.json').read_text())
    if (companion != dict(setup, arm=mean, mean_groups=5) or setup['arm'] != pair or setup['trajectory'] != pair
            or setup['mean_groups'] or setup['answer_head'] != (pair == 'S0-16') or not setup['frozen_router']
            or setup['source_stages_sha256'] != s.STABLE_STAGES_SHA or setup['refit_epochs']
            or setup['train_epochs'] != 3 or setup['seed'] != 10 or setup['rank'] != 8 or setup['alpha'] != 16
            or setup['lr'] != .001 or setup['batch_size'] != 80 or setup['eval_batch_size'] != 100):
        raise ValueError('Not a matched answer-adapter pair')
    head = 8 * (768 + setup['vocabulary']) if setup['answer_head'] else 0
    endpoint = s._jsonl(root / pair / 'stages.jsonl', evidence)
    averaged = s._jsonl(root / mean / 'stages.jsonl', evidence)
    steps = 0
    for i, (ref, router, last, avg) in enumerate(zip(reference, routers, endpoint, averaged, strict=True)):
        if (last['mean_groups'] or avg['mean_groups'] != 5 or last['stage'] != ref['stage']
                or avg != dict(last, mean_groups=5, checkpoint=avg['checkpoint'])
                or avg['checkpoint']['sha256'] == last['checkpoint']['sha256']
                or last['router_checkpoint'] != router['checkpoint'] or last['utility_updates'] != 0
                or last['train_updates'] != ref['train_updates'] or last['adaptive_parameters'] != s.ADAPTIVE_PARAMETERS
                or last['router_memory_bytes'] != router['router_memory_bytes']
                or last['trainable_parameters'] != ref['trainable_parameters'] + head
                or last['deployed_parameters'] != ref['deployed_parameters'] + (i + 1) * head):
            raise ValueError(f'Invalid paired checkpoint or parameter count: {pair}/{ref["stage"]}')
        for a, b in zip(ref['training'], last['training'], strict=True):
            if (not math.isfinite(b['loss']) or not 0 <= b['active_expert_val_wups'] <= 100
                    or any(a[k] != b[k] for k in a if k not in ('loss', 'active_expert_val_wups'))):
                raise ValueError('Changed training group, example order or step count')
        steps += last['train_updates']
    return dict(optimizer_steps=steps, router_updates=0, slurm_job=setup['slurm_job'],
                extra_per_task=head, bank_plus_utility=reference[-1]['deployed_parameters'] + len(reference) * head
                + s.ADAPTIVE_PARAMETERS, router_memory_bytes=routers[-1]['router_memory_bytes'])


def pair_report(root, pair, stable, ffn):
    evidence = {}
    reference = list(s._jsonl(ffn / 'stages.jsonl', evidence))
    routers = list(s._jsonl(stable / 'stages.jsonl', evidence))
    if (evidence[f'{ffn.name}/stages.jsonl'] != s.FFN_STAGES_SHA
            or evidence[f'{stable.name}/stages.jsonl'] != s.STABLE_STAGES_SHA):
        raise ValueError('Wrong S0-1 training or S0-8 routing reference')
    training = _training(root, pair, reference, routers, evidence)
    population = s._population()
    arms = (pair, s.ANSWER_PAIRS[pair])
    private = {a: _individual(s._jsonl(root / a / 'individual.jsonl', evidence), population) for a in arms}
    grids = {a: defaultdict(dict) for a in ('S0-8', *arms)}
    changes = {a: 0 for a in arms}
    parents = s._jsonl(stable / 'predictions.jsonl', evidence)
    traces = [s._jsonl(root / a / 'predictions.jsonl', evidence) for a in arms]
    for old, *rows in zip(parents, *traces, strict=True):
        key = old['stage'], old['task']
        s._add(grids['S0-8'][key], old)
        for arm, row in zip(arms, rows):
            _match_route(old, row)
            s._add(grids[arm][key], row)
            if old['stage'] == s.TASKS[-1]:
                changes[arm] += old['answer'] != row['answer']
    if evidence[f'{stable.name}/predictions.jsonl'] != s.STABLE_PREDICTIONS_SHA:
        raise ValueError('Wrong S0-8 predictions')
    return dict(dataset='nextqa-standard', split='val', seed=10, units='WUPS percent', training=training,
                individual=private, routed={a: s._panel(g, population) for a, g in grids.items()},
                changed_final_answers_vs_stable=changes, evidence_sha256=evidence)


def factorial(reports):
    private, routed = {}, {}
    for report in reports:
        private.update(report['individual'])
        routed.update(report['routed'])
    keys = ('AP8', 'AP7_minus_DB', 'max_Forget', 'BWT', 'acquisition')
    metrics = {a: dict(individual=private[a]['macro'], exact=private[a]['exact'], full_wups=private[a]['full_wups'],
                       **{k: routed[a][k] for k in keys}) for a in s.ANSWER_ARMS}
    effects = {}
    for a, b in [('S0-16', 'S0-8R'), ('S0-17', 'S0-8R'), ('S0-18', 'S0-8R'), ('S0-18', 'S0-16'), ('S0-18', 'S0-17')]:
        effects[f'{a} minus {b}'] = {k: v - metrics[b][k] for k, v in metrics[a].items()}
    effects['interaction'] = {k: v - effects['S0-16 minus S0-8R'][k] for k, v in effects['S0-18 minus S0-17'].items()}
    go = {}
    for arm in ('S0-16', 'S0-17', 'S0-18'):
        diff = effects[f'{arm} minus S0-8R']
        go[arm] = (diff['individual'] > 0 and min(diff['AP8'], diff['AP7_minus_DB']) >= 1.
                   and metrics[arm]['max_Forget'] < .5)
    return dict(dataset='nextqa-standard', split='val', seed=10, metrics=metrics, effects=effects, go=go,
                control_minus_original={k: routed['S0-8R'][k] - routed['S0-8'][k] for k in keys},
                individual=private, routed=routed, training_runs=[r['training'] for r in reports])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('root', 'stable', 'ffn', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--pair', choices=s.ANSWER_PAIRS, help='Omit to verify both worker reports and compare')
    args = parser.parse_args()
    if args.pair:
        result = pair_report(args.root, args.pair, args.stable, args.ffn)
    else:
        reports = []
        for arm in s.ANSWER_PAIRS:
            report = pair_report(args.root, arm, args.stable, args.ffn)
            if (args.root / arm / 'pair.json').read_text() != json.dumps(report, indent=2, allow_nan=False) + '\n':
                raise ValueError('Worker and independent paired scoring differ: ' + arm)
            reports.append(report)
        result = factorial(reports)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
