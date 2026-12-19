"""NExT-QA A+C: paired router-only refits over the same frozen S0-18 experts."""
import argparse
import json
from pathlib import Path

import torch

from ours_core.region_transport import region_targets
from ours_vlt5.src import adaptive_come
from ours_vlt5.src.come_trainer import ComeTrainer, _sha
from ours_vlt5.src.come_vlt5 import attach_come
from scripts.stage0_come import scoring, train_arm
from scripts.stage0_come.answer_study import BASE_PRIVATE, BASE_ROUTED, METRICS
from scripts.stage0_come.region_analysis import analyze
from scripts.stage0_come.router_gate import require


ARMS = ('region-kl', 'region-ot')


def _write(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')


@torch.no_grad()
def _anchor_targets(arm, student, source):
    # Only the *previous deployed student* supplies old regions. The current
    # S0-18 checkpoint supplies a proposal, never the student's initialization.
    features, padded = adaptive_come.snapshot_routes(student.utility, student.router)
    previous = padded[:, :-1]
    memory = source.router.memory
    require(len(memory) == len(student.router.memory) + 1 and all(
        j == k and torch.equal(x, y) for (x, j), (y, k) in zip(student.router.memory, memory[:-1], strict=True)),
        'Old training anchors changed across the S0-18 prefix')
    candidate, _ = source.utility(features, source.router)
    if arm == 'region-ot':
        target, info = region_targets(previous, candidate)
    else:
        target, info = padded, {}
    return features, padded, candidate, target, info


@torch.no_grad()
def _movement(old, candidate, target, actual):
    # Source→destination flow is not identifiable from the student's marginals.
    # Positive net loss per source and anchor is the *minimum* outward flow.
    def describe(p):
        return dict(min_outgoing=(old - p).clamp_min(0).mean(0)[:-1].tolist(),
                    new_mass=p[:, -1].mean().item(),
                    top1_changed=(old.argmax(1) != p.argmax(1)).sum().item())
    return dict(anchors=len(old), proposal=describe(candidate), target=describe(target),
                student=describe(actual), target_student_tv=(target - actual).abs().sum(1).mean().item() / 2)


def _refit(student, source, index, reference):
    features, old, candidate, target, plan = _anchor_targets(student.arm, student, source)
    student.router = source.router
    student.previous_routes = features, target
    task = student.stream.tasks[index]
    current = student.stream.dataset(task, 'train')
    grouped = student.stream.groups_for(current, task, 'train')
    expected = [r for r in reference['training'] if r['epoch'] == 0]
    groups = [r['group'] for r in expected]
    require(len(groups) == len(grouped) and set(groups) == set(grouped), 'Missing training group')
    updates = student._train_groups(index, groups, current, grouped, None, None, refit=True)
    student.previous_routes = None
    for ref, row in zip(expected, updates, strict=True):
        require(all(ref[k] == row[k] for k in ('group', 'epoch', 'questions', 'ids_sha256', 'group_ids_sha256', 'batches'))
                and row['updates'] == row['batches'], 'Refit changed S0-18 rows/order or skipped an update')
    with torch.no_grad():
        actual, _ = student.utility(features, student.router)
    return updates, dict(plan=plan, movement=_movement(old, candidate, target, actual))


def run(assets, baseline, output, arm):
    require(not any(output.is_relative_to(p) for p in (assets, baseline)), 'Read-only sources')
    require(_sha(baseline / 'stages.jsonl') == scoring.MEAN_STAGES_SHA, 'Expected original S0-18 trajectory')
    references = list(scoring._jsonl(baseline / 'stages.jsonl'))
    require(tuple(r['stage'] for r in references) == scoring.TASKS, 'Wrong task order')
    output.mkdir(parents=True, exist_ok=False)
    model, stream, setup = train_arm.native_session(assets, output, dc=True)
    bank = attach_come(model, 'S0-1', answer_head=True)
    gate = setup['memory_receipt_sha256']
    source = ComeTrainer('S0-18', model, bank, stream, baseline, train_arm.INITIAL_STATE, gate)
    source.utility.eval().requires_grad_(False)
    student = ComeTrainer(arm, model, bank, stream, output, train_arm.INITIAL_STATE, gate)
    student.utility = adaptive_come.UtilityRouter().to(student.device)
    student.scaler = torch.cuda.amp.GradScaler()
    setup.update(arm=arm, source='S0-18', source_stages_sha256=scoring.MEAN_STAGES_SHA,
                 router='embedding+utility', preservation='region-transport' if arm == 'region-ot' else 'previous-kl',
                 optimizer='AdamW', lr=.001, warmup_ratio=.1, clip_grad_norm=5., batch_size=80,
                 train_epochs=0, refit_epochs=1, skip_first=True, frozen_bank=True, replay_examples=0,
                 ridge_temperature=.1, teacher_temperature=.5, top_k=2, memory_per_task=62,
                 anchor_weight=1., utility_weight=1., mixed_answer_weight=.5, precision='bf16')
    _write(output / 'setup.json', setup)
    for index, ref in enumerate(references):
        source._load(baseline, index, ref['checkpoint'])
        model.requires_grad_(False)
        if index == 0:
            student.router = source.router
            student.utility.load_state_dict(source.utility.state_dict())
            updates, region = [], None
        else:
            updates, region = _refit(student, source, index, ref)
        steps = sum(r['updates'] for r in updates)
        student._answer_stage(index, [], ref['checkpoint'], 5, utility_updates=steps,
                              refit=updates, region=region, bank_checkpoint=ref['checkpoint'])
    require(_sha(output / 'individual.jsonl') == BASE_PRIVATE, 'Individual S0-18 predictions changed')
    result = analyze(output / 'predictions.jsonl')
    result.update(arm=arm, evidence={name: _sha(output / name) for name in
                  ('setup.json', 'stages.jsonl', 'individual.jsonl', 'predictions.jsonl')})
    _write(output / 'report.json', result)
    print('REGION_METRICS', arm, result['metrics'], flush=True)


def compare(root, baseline):
    require(_sha(baseline / 'predictions.jsonl') == BASE_ROUTED, 'Wrong S0-18 routing baseline')
    metrics = {'S0-18': analyze(baseline / 'predictions.jsonl')['metrics']}
    streams = []
    for arm in ARMS:
        path = root / arm
        report = json.loads((path / 'report.json').read_bytes())
        require(report['arm'] == arm and all(_sha(path / name) == report['evidence'][name]
                for name in ('setup.json', 'stages.jsonl', 'individual.jsonl', 'predictions.jsonl'))
                and report['evidence']['individual.jsonl'] == BASE_PRIVATE, 'Changed region evidence')
        metrics[arm] = report['metrics']
        streams.append(list(scoring._jsonl(path / 'stages.jsonl')))
    steps = 0
    for stage, control, ot in zip(scoring.TASKS, *streams, strict=True):
        require(control['stage'] == ot['stage'] == stage and all(control[k] == ot[k] for k in
                ('bank_checkpoint', 'utility_updates', 'router_memory_bytes', 'deployed_parameters', 'adaptive_parameters')),
                'Unmatched model or budget')
        for left, right in zip(control['refit'], ot['refit'], strict=True):
            require(all(left[k] == right[k] for k in ('group', 'ids_sha256', 'updates')), 'Unmatched refit')
        steps += ot['utility_updates']
    delta = {name: {k: metrics['region-ot'][k] - metrics[name][k] for k in METRICS}
             for name in ('S0-18', 'region-kl')}
    result = dict(dataset='nextqa-standard', split='val', seed=10, metrics=metrics, utility_updates_per_arm=steps,
                  ot_minus=delta, source_threshold=min(delta['S0-18'][k] for k in ('AP8', 'AP7_minus_DB')) >= 1.
                  and metrics['region-ot']['max_Forget'] < .5)
    _write(root / 'comparison.json', result)
    print(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('arm', choices=(*ARMS, 'compare'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--assets', type=Path)
    args = parser.parse_args()
    root, baseline = args.root.resolve(), args.baseline.resolve(strict=True)
    if args.arm == 'compare':
        compare(root, baseline)
    elif not args.assets:
        parser.error('Training requires --assets')
    else:
        run(args.assets.resolve(strict=True), baseline, root / args.arm, args.arm)


if __name__ == '__main__':
    main()
