"""Independent S0-18 contrasts and the prospectively specified S0-27 combination."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from scripts.stage0_come import answer_scoring as a, answer_study as ref, scoring as s


SINGLES = ('S0-23', 'S0-24', 'S0-25', 'S0-26')
CORRECTIONS = {'S0-28': 'ridge', 'S0-29': 'standardize'}
FOLLOWUPS = (*CORRECTIONS, 'S0-30')
ARMS = (*SINGLES, 'S0-27', *FOLLOWUPS)
HEAD_STAGES_SHA = '05d6e43d7329f14806105d4c14ec497d8db54ba11625dfd686275f940dd48ec2'


def router_mode(parts):
    task, utility = 'S0-23' in parts or parts[0] in CORRECTIONS, 'S0-26' in parts
    return 'both' if task and utility else 'task' if task else 'utility' if utility else None


def settings(parts):
    mode = router_mode(parts)
    temporal = 'S0-25' in parts or 'S0-30' in parts
    fixed = not ('S0-24' in parts or temporal)
    config = dict(components=list(parts), answer_base_sha256=s.MEAN_STAGES_SHA, source_arm='S0-8',
                source_stages_sha256=s.STABLE_STAGES_SHA, train_epochs=0 if fixed else 3, frozen_bank=fixed,
                frozen_router=not mode, refit_epochs=int(bool(mode)), mean_groups=5, answer_head=True, top_k=2,
                router='expand-' + mode if mode else 'embedding+utility', utility_hidden=None if mode else 128,
                ridge_temperature=None if mode else .1, distance_scale=.2 if mode else None,
                teacher_temperature=.5 if 'S0-26' in parts else None,
                temporal_width=64 if temporal else 0)
    if parts[0] in CORRECTIONS:
        correction = CORRECTIONS[parts[0]]
        config.update(source_arm='S0-23', source_stages_sha256=HEAD_STAGES_SHA, frozen_router=True,
                      refit_epochs=0, correction=correction, ridge_temperature=.1 if correction == 'ridge' else None)
    if 'S0-30' in parts:
        config.update(temporal_gate='question-motion-straight-through')
    return config


def choose(passed):
    # User-approved exploratory all-four fallback; never designate a failed singleton a winner.
    selected = tuple(k for k in SINGLES if passed[k])
    return selected if len(selected) >= 2 else SINGLES


def components(arm, root, baseline):
    if arm in SINGLES or arm in FOLLOWUPS:
        return (arm,)
    if arm != 'S0-27':
        raise ValueError('Unknown expansion treatment')
    return choose({k: verified(root / k, baseline)['go'] for k in SINGLES})


def _check_selection(selection, count, rows):
    if not count:
        if selection is not None:
            raise ValueError('Unexpected warm selection')
        return
    nll = selection['mean_nll']
    if (len(nll) != count or any(not 0 <= v < math.inf for v in nll) or selection['questions'] != rows
            or selection['source'] != nll.index(min(nll))):
        raise ValueError('Invalid source selection or incomplete training coverage')


def _training(output, baseline, parts, evidence, prior):
    setup = json.loads((output / 'setup.json').read_bytes())
    expected = s._pinned(baseline / 'setup.json', ref.BASE_SETUP)
    del expected['trajectory']
    expected.update(settings(parts), arm=output.name, slurm_job=setup['slurm_job'])
    if setup != expected:
        raise ValueError('Protocol changed: ' + ', '.join(sorted(k for k in setup.keys() | expected.keys()
                                                               if setup.get(k) != expected.get(k))))
    old, new = [list(s._jsonl(d / 'stages.jsonl', evidence)) for d in (baseline, output)]
    if evidence['S0-18/stages.jsonl'] != s.MEAN_STAGES_SHA:
        raise ValueError('Wrong S0-18 stage receipts')
    fixed, mode = setup['frozen_bank'], router_mode(parts)
    correction = output.name in CORRECTIONS
    if correction:
        heads_source = list(s._jsonl(prior / 'S0-23/stages.jsonl', evidence))
        if evidence['S0-23/stages.jsonl'] != HEAD_STAGES_SHA or len(heads_source) != len(s.TASKS):
            raise ValueError('Wrong frozen S0-23 heads')
    private = 4_088_064 + 8 * (768 + setup['vocabulary']) + (111_616 if setup['temporal_width'] else 0)
    if output.name == 'S0-30':
        private += 2 * 768 + 1
    by_task = {}
    for i, (task, parent, stage) in enumerate(zip(s.TASKS, old, new, strict=True)):
        groups = [r for r in parent['training'] if r['epoch'] == 0]
        rows = sum(r['questions'] for r in groups)
        updates = sum(r['updates'] for r in groups) if not setup['frozen_router'] else 0
        expected_router = heads_source[i]['checkpoint'] if correction else parent['router_checkpoint']
        heads = (i+1) * 2816 * (2 if mode == 'both' else 1) if mode else s.ADAPTIVE_PARAMETERS
        if (stage['stage'] != task or stage['mean_groups'] != 5 or stage['rank'] != 8 or stage['trainable_parameters']
                or stage['adapter_trainable'] != (0 if fixed else private)
                or stage['bank_checkpoint'] != (parent['checkpoint'] if fixed else None)
                or stage['router_checkpoint'] != expected_router
                or stage['deployed_parameters'] != private * (i+1) or stage['adaptive_parameters'] != heads
                or stage['router_memory_bytes'] != parent['router_memory_bytes'] or stage['utility_updates'] != updates
                or stage['train_updates'] != (0 if fixed else parent['train_updates'])
                or fixed and stage['training']):
            raise ValueError(f'Invalid frozen parameters, budget or source: {task}')
        if not fixed:
            ref._training_rows(output.name, parent, stage)
        _check_selection(stage['selection'], i if 'S0-24' in parts else 0, rows)
        for orig, fit in zip(groups if updates else (), stage['refit'], strict=True):
            if (any(orig[k] != fit[k] for k in ('group', 'epoch', 'questions', 'batches', 'updates', 'ids_sha256',
                                                'group_ids_sha256')) or not math.isfinite(fit['loss'])):
                raise ValueError('Changed router training population, order, budget or nonfinite loss')
        by_task[task] = dict(selection=stage['selection'], train_updates=stage['train_updates'], router_updates=updates)
    restore = json.loads((output / 'restore.json').read_bytes())
    population = s._population()
    if (restore['checkpoint'] != new[-1]['checkpoint'] or
            not all(q in population[t] for t, q in zip(s.TASKS, restore['matched'], strict=True))):
        raise ValueError('Wrong final checkpoint restore evidence')
    return dict(slurm_job=setup['slurm_job'], optimizer_steps=sum(r['train_updates'] for r in new),
                router_updates=sum(r['utility_updates'] for r in new), by_task=by_task,
                bank_plus_utility=new[-1]['deployed_parameters'] + new[-1]['adaptive_parameters'],
                router_memory_bytes=new[-1]['router_memory_bytes'], final_checkpoint=new[-1]['checkpoint'])


def report(output, baseline, parts, prior=None):
    arm = output.name
    evidence = {}
    training = _training(output, baseline, parts, evidence, prior)
    population = s._population()
    direct = {d.name: a._individual(s._jsonl(d / 'individual.jsonl', evidence), population) for d in (baseline, output)}
    fixed, mode = settings(parts)['frozen_bank'], router_mode(parts)
    if (evidence['S0-18/individual.jsonl'] != ref.BASE_PRIVATE or
            fixed and evidence[arm + '/individual.jsonl'] != ref.BASE_PRIVATE):
        raise ValueError('Wrong baseline or changed individual answers with a frozen bank')
    grids = {k: defaultdict(dict) for k in direct}
    changed = route_changes = n = 0
    top1, temporal = defaultdict(int), defaultdict(list)
    for base, row in zip(*(s._jsonl(d / 'predictions.jsonl', evidence) for d in (baseline, output)), strict=True):
        if any(base[k] != row[k] for k in ('stage', 'task', 'phase', 'tau', 'question_id')):
            raise ValueError('Wrong question stream')
        if mode:
            s._validate_route(row, s.TASKS.index(row['stage']) + 1)
            expected_weight = 0. if arm == 'S0-29' else {'task': 1., 'utility': 0., 'both': .5}[mode]
            if row['ridge_weight'] != expected_weight:
                raise ValueError('Wrong branch weight')
        else:
            a._match_route(base, row)
        key = row['stage'], row['task']
        s._add(grids['S0-18'][key], base)
        s._add(grids[arm][key], row)
        n += 1
        if arm == 'S0-30':
            mass = row['temporal_mass']
            if not any(math.isclose(mass, x, abs_tol=1e-6) for x in (0., 1., *row['expert_weights'])):
                raise ValueError('Impossible temporal mass for the routed experts')
            if row['stage'] == s.TASKS[-1]:
                temporal[row['task']].append(mass)
        if row['stage'] == s.TASKS[-1]:
            top1[s.TASKS[row['expert_ids'][0]]] += 1
            changed += base['answer'] != row['answer']
            route_changes += base['expert_ids'][0] != row['expert_ids'][0]
    if evidence['S0-18/predictions.jsonl'] != ref.BASE_ROUTED or n != 30221:
        raise ValueError('Incorrect baseline or trace length')
    routed = {k: s._panel(grid, population) for k, grid in grids.items()}
    delta = {k: routed[arm][k] - routed['S0-18'][k] for k in ref.METRICS}
    delta.update({k: direct[arm][k] - direct['S0-18'][k] for k in ('macro', 'exact', 'full_wups')})
    go = (min(delta['AP8'], delta['AP7_minus_DB']) >= 1 and routed[arm]['max_Forget'] < .5
          and (fixed or delta['macro'] > 0))
    diagnostics = {}
    if arm in FOLLOWUPS:
        control = 'S0-25' if temporal else 'S0-23'
        digest = ('b0a4ceefba9050af65f7d4b2b2cb35f2d08254aa8523efde013b5f6814dae3a1' if temporal else
                  '8cb4c1e9021e5b19d29cb04dbf26557b778465e66ee8d910473b19e79ec3ac88')
        prev = s._pinned(prior / control / 'report.json', digest)['routed'][control]
        diagnostics.update(control=control, final_top1=dict(top1),
                           delta_vs_control={k: routed[arm][k] - prev[k] for k in ref.METRICS})
        if temporal:
            diagnostics['temporal_mass'] = {k: dict(mean=s._mean(v), bypass=sum(x == 0 for x in v), n=len(v))
                                            for k, v in temporal.items()}
    return dict(arm=arm, components=list(parts), dataset='nextqa-standard', split='val', seed=10,
                individual=direct, routed=routed, training=training, delta_vs_S0_18=delta, go=go,
                changed_final_answers=changed, changed_final_top1=route_changes, routed_rows=n, evidence_sha256=evidence,
                **diagnostics)


def verified(output, baseline, parts=None, prior=None):
    data = report(output, baseline, parts or (output.name,), prior)
    if (output / 'report.json').read_text() != json.dumps(data, indent=2, allow_nan=False) + '\n':
        raise ValueError('Recomputed report differs for ' + output.name)
    return data


def compare(root, baseline, prior=None):
    if prior:
        reports = {k: verified(root / k, baseline, prior=prior) for k in FOLLOWUPS}
        details = {k: {key: r[key] for key in ('control', 'final_top1', 'delta_vs_control')} for k, r in reports.items()}
        details['S0-30']['temporal_mass'] = reports['S0-30']['temporal_mass']
    else:
        reports = {k: verified(root / k, baseline) for k in SINGLES}
        passed = {k: r['go'] for k, r in reports.items()}
        parts = choose(passed)
        reports['S0-27'] = verified(root / 'S0-27', baseline, parts)
        details = dict(components=list(parts), exploratory_fallback=sum(passed.values()) < 2)
    metrics = {}
    for row in reports.values():
        for arm, scores in row['routed'].items():
            metrics[arm] = dict(individual=row['individual'][arm]['macro'], **{k: scores[k] for k in ref.METRICS})
    return dict(metrics=metrics, **details,
                **{k: {arm: r[k] for arm, r in reports.items()} for k in
                   ('go', 'delta_vs_S0_18', 'training', 'changed_final_answers', 'changed_final_top1')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--prior', type=Path, help='S0-23 and S0-25 run root for the three follow-ups')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.arm:
        if (args.arm in FOLLOWUPS) != bool(args.prior):
            parser.error('--prior is required only for S0-28..30')
        data = report(args.root / args.arm, args.baseline, components(args.arm, args.root, args.baseline), args.prior)
    else:
        data = compare(args.root, args.baseline, args.prior)
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    with args.output.open('xb') as f:
        f.write(raw)
    print(hashlib.sha256(raw).hexdigest(), args.output)


if __name__ == '__main__':
    main()
