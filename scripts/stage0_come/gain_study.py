"""Chronological, paired WUPS-gain routing over a sealed Region-OT trajectory."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from ours_core import region_gain
from ours_vlt5.src.adaptive_come import UtilityRouter, _top_two
from ours_vlt5.src.come_trainer import ComeTrainer, _jsonl, _sha
from ours_vlt5.src.come_vlt5 import attach_come, embedding_router_features
from scripts.stage0_come import scoring, train_arm
from scripts.stage0_come.gain_scoring import ACTIONS, ARMS, compare
from scripts.stage0_come.region_study import _write
from scripts.stage0_come.router_gate import id_digest, require


SOURCE_SHA = '646101315e605bb6a4171b72919ea54be6dda8b6b885f6c7e075b59edb0ac7e8'


def _routes(prob):
    ids, weights = _top_two(prob)
    if ids.size(1) == 1:
        return [(ids, weights)]
    hard = weights.new_tensor([1., 0.]).expand_as(weights)
    return [(ids, weights), (ids, hard), (ids, torch.full_like(weights, .5)), (ids.flip(1), hard)]


def _generate(source, batch, routes):
    active = source.bank.active
    outputs = []
    try:
        for ids, weights in routes:
            source.bank.set_mixture(ids, weights)
            outputs.append(source.model.test_step(batch)['pred_ans'])
    finally:
        source.bank.set_active(active)
    if len(outputs) == 1:
        outputs *= len(ACTIONS)  # CW has only the keep action, including in the oracle.
    return zip(*outputs, strict=True)


def _credits(candidates, score, reference):
    # The four paths often generate the same string. Cache only within this annotation.
    values = {a: score(reference, a) for a in dict.fromkeys(candidates)}
    return [values[a] for a in candidates]


def _train(source, stage, ridge):
    stream, task = source.stream, stage['stage']
    current = stream.dataset(task, 'train')
    groups = stream.groups_for(current, task, 'train')
    require(sorted(r['group'] for r in stage['refit']) == sorted(groups), 'Training groups differ')
    evaluator = stream.data.VQAEvaluator()  # No ID lookup; use each training row's own reference.

    def score(reference, answer):
        return scoring._answer_wups(evaluator, answer, reference)

    rows, total = 0, torch.zeros(len(ACTIONS), device=source.device, dtype=torch.float64)
    for ref in stage['refit']:
        loader = stream.loader(current, groups[ref['group']], training=True)
        loader.sampler.set_epoch(0)
        ids = []
        for batch in loader:
            ids.extend(batch['question_ids'])
            features = embedding_router_features(source.model, batch)
            prob, _ = source.utility(features, source.router)
            candidates = _generate(source, batch, _routes(prob))
            rewards = [_credits(answers, score, label) for answers, label in
                       zip(candidates, batch['answers'], strict=True)]
            scores = torch.tensor(rewards, device=source.device, dtype=torch.float64)
            ridge.observe(features, prob, scores)
            total += scores.sum(0)
        require(len(loader) == ref['batches'] and len(ids) == ref['questions'] and id_digest(ids) == ref['ids_sha256'],
                f'Changed training population/order: {task}/{ref["group"]}')
        rows += len(ids)
    weight = ridge.fit()
    anchors = torch.cat([x for x, _ in source.router.memory]).to(source.device)
    prob, _ = source.utility(anchors, source.router)
    prices, stats = region_gain.budget_prices(prob, region_gain.predict(anchors, prob, weight))
    return weight, prices, dict(train_rows=rows, train_wups_pct=(100 * total / rows).tolist(),
                                anchors=len(anchors), prices=prices.tolist(), movement=stats)


def _decide(features, prob, weight, prices):
    if prob.size(1) == 1:
        return prob.new_zeros(len(prob), 4), prob.new_zeros(len(prob), 2, dtype=torch.long)
    gains = region_gain.predict(features, prob, weight)
    return gains, torch.stack((region_gain.select(prob, gains), region_gain.select(prob, gains, prices)), 1)


def _validate(source, index, weight, prices, traces, actions, original):
    stream = source.stream
    for task in stream.tasks[:index + 1]:
        for batch in stream.val_loader(task):
            features = embedding_router_features(source.model, batch)
            prob, gate = source.utility(features, source.router)
            gains, choices = _decide(features, prob, weight, prices)
            routes = _routes(prob)
            predictions = _generate(source, batch, routes)
            paths = [(ids.tolist(), mass.tolist()) for ids, mass in routes]
            for i, (q, g, choice, mix, answers) in enumerate(zip(batch['question_ids'], gains.tolist(),
                    choices.tolist(), gate.tolist(), predictions, strict=True)):
                scores = _credits(answers, lambda key, a: scoring.native_val_wups(stream.evaluator, key, a), q)
                key = dict(stage=stream.tasks[index], task=task, question_id=q)
                row = dict(**key, phase='post', split='val', tau=None, ridge_weight=mix)
                base = next(original)
                require(base == dict(**row, answer=answers[0], wups=scores[0], expert_ids=paths[0][0][i],
                                     expert_weights=paths[0][1][i]), f'Region-OT replay differs: {key}')
                _jsonl(actions, dict(**key, gains=g, choices=choice, answers=answers, scores=scores))
                for trace, action in zip(traces, choice, strict=True):
                    ids, mass = paths[action]
                    _jsonl(trace, dict(**row, answer=answers[action], wups=scores[action],
                                       expert_ids=ids[i], expert_weights=mass[i]))


@torch.no_grad()
def run(assets, baseline, root):
    require(not any(root.is_relative_to(p) for p in (assets, baseline)), 'Read-only sources')
    require(_sha(baseline / 'stages.jsonl') == SOURCE_SHA, 'Wrong Region-OT trajectory')
    root.mkdir(parents=True, exist_ok=False)
    model, stream, setup = train_arm.native_session(assets, root, dc=True)
    bank = attach_come(model, 'S0-1', answer_head=True)
    source = ComeTrainer('region-ot', model, bank, stream, baseline, train_arm.INITIAL_STATE,
                         setup['memory_receipt_sha256'])
    source.utility = UtilityRouter().to(source.device).eval().requires_grad_(False)
    ridge = region_gain.GainRidge(source.device)
    _write(root / 'setup.json', dict(**setup, source_stages_sha256=SOURCE_SHA, actions=ACTIONS, arms=ARMS,
                                     frozen_source=True, replay_examples=0, ridge=1., train_batch_size=80))
    original = scoring._jsonl(baseline / 'predictions.jsonl')
    with ExitStack() as stack:
        traces = []
        for arm in ARMS:
            (root / arm).mkdir()
            traces.append(stack.enter_context((root / arm / 'predictions.jsonl').open('x')))
        actions = stack.enter_context((root / 'actions.jsonl').open('x'))
        stages = stack.enter_context((root / 'stages.jsonl').open('x'))
        for index, (task, stage) in enumerate(zip(stream.tasks, scoring._jsonl(baseline / 'stages.jsonl'), strict=True)):
            require(stage['stage'] == task, 'Wrong task order')
            source._load(baseline, index, stage['checkpoint'])
            model.requires_grad_(False)
            weight = prices = None
            stats = dict(train_rows=0)
            if index:
                weight, prices, stats = _train(source, stage, ridge)
                path = root / f'gain-{index:02d}.pt'
                torch.save(dict(weight=weight.cpu(), prices=prices.cpu(), source=stage['checkpoint']), path)
                stats.update(policy_sha256=_sha(path), policy_bytes=path.stat().st_size)
            _validate(source, index, weight, prices, traces, actions, original)
            _jsonl(stages, dict(stage=task, checkpoint=stage['checkpoint'], **stats))
            for out in (*traces, actions, stages):
                out.flush()
            print('GAIN_STAGE', task, stats['train_rows'], flush=True)
        require(next(original, None) is None, 'Incomplete Region-OT replay')
    report = compare(root, baseline)
    _write(root / 'comparison.json', report)
    print('GAIN_COMPLETE', _sha(root / 'comparison.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ('assets', 'baseline', 'root'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.assets.resolve(strict=True), args.baseline.resolve(strict=True), args.root.resolve())
