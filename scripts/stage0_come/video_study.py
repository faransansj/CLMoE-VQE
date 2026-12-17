"""V1–V5: inference-only interventions on the eight sealed S0-21 validation stages."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path

from . import scoring, train_arm
from .native_gate_inputs import _verify
from .router_gate import require
from .video_scoring import CONDITIONS, PREDICTIONS_SHA256

STAGES_SHA256 = '275f809db5e09e4f54de332bbf2dbd4a3a1446bf2d7bec8f5f309a47d7a26e2b'


@contextmanager
def _audit_blind_mask(model, width):
    """Check the effective encoder and decoder masks, not just generate's kwargs."""
    seen = set()

    def inspect(module, args, kwargs):
        encoder = module is model.encoder
        mask = kwargs.get('vis_attention_mask' if encoder else 'encoder_attention_mask')
        require(mask is not None and mask.size(1) >= width and not mask[:, -width:].any(),
                'Generation exposed masked visual tokens')
        if not encoder:
            require(mask[:, :-width].any(dim=1).all(), 'BlindQA masked text as well')
        seen.add(module)

    hooks = [module.register_forward_pre_hook(inspect, with_kwargs=True) for module in (model.encoder, model.decoder)]
    try:
        yield
        require(len(seen) == 2, 'BlindQA must mask both encoder and cross-attention')
    finally:
        for hook in hooks:
            hook.remove()


def _predict(trainer, condition, batch, reference, donors, dataset, *, audit=False):
    import torch
    from ours_vlt5.src.adaptive_come import _top_two
    from ours_vlt5.src.come_vlt5 import embedding_router_features
    from ours_vlt5.src.video_interventions import ablate, perturb

    kind, _, mode = condition.partition('-')
    videos = [qid.rsplit('_', 1)[0] for qid in batch['question_ids']]
    if kind in ('V1', 'V2', 'V3', 'V4'):
        feats, videos = perturb(kind, batch['vis_feats'], videos, donors, dataset)
        batch = dict(batch, vis_feats=feats)
    model, bank = trainer.model, trainer.bank
    if mode == 'reroute' or condition == 'baseline':
        features = embedding_router_features(model, batch)
        prob, gate = trainer.utility(features, trainer.router)
        ids, weights = _top_two(prob)
        id_rows, masses, gates = ids.tolist(), weights.tolist(), gate.tolist()
    else:
        # Do not recompute this branch, even when a perturbation preserves the mean.
        id_rows = [r['expert_ids'] for r in reference]
        masses = [r['expert_weights'] for r in reference]
        gates = [r['ridge_weight'] for r in reference]
        ids = torch.tensor(id_rows, dtype=torch.long, device=trainer.device)
        weights = torch.tensor(masses, dtype=torch.float32, device=trainer.device)

    kwargs = {}
    if kind == 'V1':
        kwargs['vis_attention_mask'] = torch.zeros(feats.shape[:2], device=trainer.device, dtype=torch.long)
    active = bank.active
    try:
        bank.set_mixture(ids, weights)
        with (ablate(bank, condition) if kind == 'V5' else nullcontext()), (
                _audit_blind_mask(model, feats.size(1)) if kind == 'V1' and audit else nullcontext()):
            answers = model.test_step(batch, **kwargs)['pred_ans']
    finally:
        bank.set_active(active)
    return zip(videos, answers, id_rows, masses, gates, strict=True)


def _evaluate(trainer, source, stages, condition, out):
    from ours_vlt5.src.come_trainer import _jsonl
    from ours_vlt5.src.video_interventions import donor_map

    stream = trainer.stream
    donors = {}
    if condition.startswith('V2-'):
        # One global permutation over unique validation videos. No answer or type conditioning.
        donors = donor_map([str(r['video']) for t in stream.tasks for r in stream.dataset(t, 'val').data])
    reference = scoring._jsonl(source / 'predictions.jsonl')
    for index, stage in enumerate(stream.tasks):
        trainer._load(source, index, stages[index]['checkpoint'])
        trainer.model.requires_grad_(False)
        trainer.utility.requires_grad_(False).eval()
        for task in stream.tasks[:index+1]:
            loader = stream.val_loader(task)
            for step, batch in enumerate(loader):
                qids = batch['question_ids']
                refs = [next(reference) for _ in qids]
                require(all((r['stage'], r['task'], r['question_id']) == (stage, task, q)
                            for r, q in zip(refs, qids)), 'Native order differs from S0-21')
                results = _predict(trainer, condition, batch, refs, donors, stream.validation[task],
                                   audit=step == 0 and task == stage)
                for q, (video, answer, ids, weights, gate) in zip(qids, results, strict=True):
                    gold = str(stream.evaluator.dataset.id2datum[q]['answer'])
                    _jsonl(out, dict(stage=stage, task=task, phase='post', split='val', tau=None,
                                     question_id=q, video_id=video, answer=answer, expert_ids=ids,
                                     expert_weights=weights, ridge_weight=gate,
                                     wups=scoring.native_val_wups(stream.evaluator, q, answer),
                                     exact=answer.casefold().split() == gold.casefold().split()))
        out.flush()
        print('VIDEO_STAGE', condition, stage, flush=True)
    require(next(reference, None) is None, 'Unconsumed source predictions')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    opts = parser.parse_args(argv)
    source = opts.source.resolve(strict=True)
    assets = opts.assets.resolve(strict=True)
    output = opts.root.resolve() / opts.condition
    require(not output.is_relative_to(source) and not output.is_relative_to(assets), 'Read-only inputs')
    _verify(source / 'stages.jsonl', STAGES_SHA256)
    _verify(source / 'predictions.jsonl', PREDICTIONS_SHA256)
    stages = list(scoring._jsonl(source / 'stages.jsonl'))
    require(tuple(r['stage'] for r in stages) == scoring.TASKS, 'S0-21 trajectory differs')
    output.mkdir(parents=True, exist_ok=False)
    model, stream, setup = train_arm.native_session(assets, output, dc=True)
    import torch
    from ours_vlt5.src.come_trainer import ComeTrainer
    from ours_vlt5.src.come_vlt5 import attach_come

    bank = attach_come(model, 'S0-1', answer_head=True)
    trainer = ComeTrainer('S0-21', model, bank, stream, output, train_arm.INITIAL_STATE, setup['memory_receipt_sha256'])
    setup.update(condition=opts.condition, source_arm='S0-21', source_stages_sha256=STAGES_SHA256,
                 source_trace_sha256=PREDICTIONS_SHA256, checkpoints=[r['checkpoint'] for r in stages],
                 optimizer_steps=0, top_k=2, router='embedding+utility')
    with (output / 'setup.json').open('x') as out:
        json.dump(setup, out, indent=2, allow_nan=False)
    with torch.no_grad(), (output / 'predictions.jsonl').open('x') as out:
        _evaluate(trainer, source, stages, opts.condition, out)


if __name__ == '__main__':
    main()
