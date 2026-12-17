"""S0-19..22: compare one isolated adapter or routing change with the same S0-18."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from scripts.stage0_come import answer_scoring as a, scoring as s


BASE_SETUP = 'c0eee1638bb06441169f701fb39883471bf0c7ffbc7461cbd6ffde72c19460c4'
BASE_PRIVATE = '4a211d53151767a5c2a695c10f59f9468187fe9b08f309178919191790eaec36'
BASE_ROUTED = '77568cff30423c99ff260f20f5b1f494f70d8a52880c8da4a1b9d6ccbecfd75d'
LAYER_ROUTED = 'e646788bfdaf684bc8bd287e1ad49397358c44b8f2979a5527e450064f278e55'
METRICS = ('AP8', 'AP7_minus_DB', 'max_Forget', 'acquisition', 'BWT')


def task_rank(entropy):
    if not 0 <= entropy <= 1 + 1e-12:
        raise ValueError('Invalid normalized answer entropy')
    return 4 if entropy < 1/3 else 8 if entropy < 2/3 else 12


def _setup(output, baseline):
    arm = output.name
    layered = arm == 'S0-22'
    setup = json.loads((output / 'setup.json').read_bytes())
    expected = s._pinned(baseline / 'setup.json', BASE_SETUP)
    del expected['trajectory']
    expected.update(arm=arm, treatment=s.ANSWER_STUDIES[arm], slurm_job=setup['slurm_job'],
                    answer_base_sha256=s.MEAN_STAGES_SHA, frozen_bank=layered)
    if layered:
        expected.update(train_epochs=0, source_arm='S0-14', source_stages_sha256=s.LAYER_STAGES_SHA)
    elif arm == 'S0-20':
        expected.update(rank=[4, 8, 12], alpha=[8, 16, 24])
    elif arm == 'S0-21':
        expected.update(distillation_temperature=2., distillation_weight=.25)
    if setup != expected:
        raise ValueError('Changed protocol: ' + ', '.join(sorted(k for k in setup.keys() | expected.keys()
                                                               if setup.get(k) != expected.get(k))))
    return setup


def _training_rows(arm, old, new):
    details = dict(rank=new['rank'], updates=new['train_updates'])
    if arm == 'S0-22':
        if new['training'] or new['bank_checkpoint'] != old['checkpoint']:
            raise ValueError('Expected original S0-18 bank without updates')
        return details
    if arm == 'S0-20':
        details['answer_entropy'] = new['answer_entropy']
    masses = {}
    wins = opportunities = 0
    max_gap = 0.
    for ref, row in zip(old['training'], new['training'], strict=True):
        if (any(ref[k] != row[k] for k in ('group', 'epoch', 'questions', 'batches', 'updates', 'ids_sha256',
                                          'group_ids_sha256')) or not math.isfinite(row['loss'])
                or not 0 <= row['active_expert_val_wups'] <= 100):
            raise ValueError('Different training stream, budget or nonfinite training result')
        if arm == 'S0-19':
            max_gap = max(max_gap, abs(ref['loss'] - row['loss']))
            if row['epoch'] == 2:
                mass = math.sqrt(row['questions']) * math.exp(-row['loss'])
                if not math.isclose(mass, row['mean_mass']):
                    raise ValueError('Incorrect training-only group weight')
                masses[row['group']] = mass
        kd = arm == 'S0-21' and old['stage'] != s.TASKS[0]
        if kd:
            if (not 0 <= row['teacher_selected'] <= row['questions'] or row['gated_kl'] < -1e-6
                    or not math.isclose(row['loss'], row['ce'] + .25 * row['gated_kl'], abs_tol=1e-6, rel_tol=1e-5)):
                raise ValueError('Inconsistent gated distillation loss')
            wins += row['teacher_selected']
            opportunities += row['questions']
        elif 'teacher_selected' in row:
            raise ValueError('Unexpected previous teacher')
    if masses:
        total = math.fsum(masses.values())
        details.update(weights={k: v / total for k, v in masses.items()}, max_train_loss_gap=max_gap)
    if opportunities:
        details.update(teacher_selected=wins, eligible_rows=opportunities)
    return details


def _receipts(output, baseline, router, evidence):
    arm = output.name
    setup = _setup(output, baseline)
    layered = arm == 'S0-22'
    parents, routes, stages = [list(s._jsonl(d / 'stages.jsonl', evidence)) for d in (baseline, router, output)]
    if (evidence['S0-18/stages.jsonl'] != s.MEAN_STAGES_SHA
            or evidence[setup['source_arm'] + '/stages.jsonl'] != setup['source_stages_sha256']):
        raise ValueError('Changed baseline or router checkpoint receipts')
    params = 0
    by_task = {}
    for task, ref, route, new in zip(s.TASKS, parents, routes, stages, strict=True):
        rank = task_rank(new['answer_entropy']) if arm == 'S0-20' else 8
        # Fixed native visual branch plus 132 internal projections and the answer projection.
        private = 1_581_312 + rank * (2_506_752 // 8 + 768 + setup['vocabulary'])
        params += private
        if (new['stage'] != task or new['rank'] != rank or new['mean_groups'] != 5 or new['utility_updates']
                or new['router_checkpoint'] != route['checkpoint'] or new['adaptive_parameters'] != route['adaptive_parameters']
                or new['router_memory_bytes'] != ref['router_memory_bytes'] or new['deployed_parameters'] != params
                or new['train_updates'] != (0 if layered else ref['train_updates'])
                or new['trainable_parameters'] != (0 if layered else private)):
            raise ValueError(f'Invalid treatment or deployment cost: {arm}/{task}')
        by_task[task] = _training_rows(arm, ref, new)
    return dict(slurm_job=setup['slurm_job'], optimizer_steps=sum(r['train_updates'] for r in stages),
                router_updates=0, by_task=by_task, bank_plus_utility=params + stages[-1]['adaptive_parameters'],
                router_memory_bytes=stages[-1]['router_memory_bytes'])


def _match_layers(old, row):
    s._check_blocks(row, s.TASKS.index(row['stage']) + 1)
    if (row['block_ids'] != old['block_ids'] or any(not math.isclose(x, y, abs_tol=1e-6)
            for u, v in zip(row['block_weights'], old['block_weights'], strict=True)
            for x, y in zip(u, v, strict=True))):
        raise ValueError('Mismatch with learned S0-14 block routes')


def study_report(output, baseline, router):
    arm, layered = output.name, output.name == 'S0-22'
    evidence = {}
    training = _receipts(output, baseline, router, evidence)
    population = s._population()
    direct = {d.name: a._individual(s._jsonl(d / 'individual.jsonl', evidence), population) for d in (baseline, output)}
    if (evidence['S0-18/individual.jsonl'] != BASE_PRIVATE
            or layered and evidence[f'{arm}/individual.jsonl'] != BASE_PRIVATE):
        raise ValueError('Wrong baseline or changed individual predictions after router replacement')
    grids = {d.name: defaultdict(dict) for d in (baseline, output, router)}
    changed = n = 0
    traces = [s._jsonl(d / 'predictions.jsonl', evidence) for d in (baseline, output, router)]
    for ref, new, source in zip(*traces, strict=True):
        a._match_route(source, new)
        if layered:
            _match_layers(source, new)
        elif 'block_ids' in new or 'block_weights' in new:
            raise ValueError('Expected global S0-8 routing')
        if any(ref[k] != new[k] for k in ('stage', 'task', 'question_id', 'phase', 'tau')):
            raise ValueError('Changed evaluation stream')
        key = new['stage'], new['task']
        for name, row in ((baseline.name, ref), (arm, new), (router.name, source)):
            s._add(grids[name][key], row)
        n += 1
        if new['stage'] == s.TASKS[-1]:
            changed += ref['answer'] != new['answer']
    if (evidence['S0-18/predictions.jsonl'] != BASE_ROUTED
            or evidence[f'{router.name}/predictions.jsonl'] != (LAYER_ROUTED if layered else s.STABLE_PREDICTIONS_SHA)):
        raise ValueError('Wrong reference prediction source')
    routed = {k: s._panel(g, population) for k, g in grids.items()}
    delta = {k: routed[arm][k] - routed['S0-18'][k] for k in METRICS}
    for k in ('macro', 'exact', 'full_wups'):
        delta[k] = direct[arm][k] - direct['S0-18'][k]
    go = ((layered or delta['macro'] > 0) and min(delta['AP8'], delta['AP7_minus_DB']) >= 1.
          and routed[arm]['max_Forget'] < .5)
    return dict(arm=arm, dataset='nextqa-standard', split='val', seed=10, units='WUPS percent', training=training,
                individual=direct, routed=routed, delta_vs_S0_18=delta, go=go, matched_routes=n,
                changed_final_answers=changed, evidence_sha256=evidence)


def comparison(root, baseline, stable, layers):
    reports = {}
    for arm in s.ANSWER_STUDIES:
        d = root / arm
        report = study_report(d, baseline, layers if arm == 'S0-22' else stable)
        if (d / 'report.json').read_text() != json.dumps(report, indent=2, allow_nan=False) + '\n':
            raise ValueError('Local and cluster results differ: ' + arm)
        reports[arm] = report
    routed, direct = {}, {}
    for report in reports.values():
        routed.update(report['routed'])
        direct.update(report['individual'])
    metrics = {k: dict(individual=v['macro'], exact=v['exact'], full_wups=v['full_wups'],
                       **{m: routed[k][m] for m in METRICS}) for k, v in direct.items()}
    interaction = {m: routed['S0-22'][m] - routed['S0-18'][m] - routed['S0-14'][m] + routed['S0-8'][m]
                   for m in METRICS}
    return dict(dataset='nextqa-standard', split='val', seed=10, metrics=metrics, individual=direct, routed=routed,
                router_interaction=interaction, **{key: {k: r[key] for k, r in reports.items()} for key in
                    ('go', 'delta_vs_S0_18', 'changed_final_answers', 'matched_routes', 'training', 'evidence_sha256')})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('root', 'baseline', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--study', choices=s.ANSWER_STUDIES, help='Omit to independently score all four arms')
    parser.add_argument('--router', type=Path, required=True, help='Frozen S0-8, or S0-14 for a single S0-22 run')
    parser.add_argument('--layers', type=Path, help='S0-14 in combined mode')
    opts = parser.parse_args()
    if bool(opts.study) == bool(opts.layers):
        parser.error('Pass --study for one arm, or --layers for the comparison')
    if opts.study:
        result = study_report(opts.root / opts.study, opts.baseline, opts.router)
    else:
        result = comparison(opts.root, opts.baseline, opts.router, opts.layers)
    with opts.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
