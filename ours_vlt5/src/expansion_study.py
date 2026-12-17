"""S0-23..27. Frozen mean experts for inference, endpoints only for warm starts."""
from collections import Counter
import json

import torch

from scripts.stage0_come import scoring
from scripts.stage0_come.expansion_study import CORRECTIONS, router_mode, settings
from scripts.stage0_come.router_gate import require
from .come_trainer import ComeTrainer, GroupMean, _qid, _sha
from .expand_router import ExpandRouter, expert_nll


@torch.no_grad()
def select_and_expand(trainer, train, endpoints):
    """Compare all prior endpoints on the complete current training partition, not validation."""
    bank = trainer.bank
    require(len(endpoints) == bank.num_experts and endpoints, 'Missing endpoint for selective initialization')
    total = torch.zeros(bank.num_experts, device=trainer.device, dtype=torch.float64)
    ids = []
    try:
        for warm in endpoints:
            for p, endpoint, _ in warm:
                p.set_(endpoint)
        for batch in trainer.stream.loader(train):
            ids.extend(batch['question_ids'])
            inputs = {k: batch[k].to(trainer.device) for k in ('input_ids', 'vis_feats')}
            with torch.autocast(device_type=trainer.device.type, dtype=torch.bfloat16):
                losses = expert_nll(trainer.model, bank, batch, inputs)
            total.add_(losses.sum(0, dtype=torch.float64))
        require(ids == [_qid(r) for r in train.data] and torch.isfinite(total).all(), 'Invalid source selection stream')
        winner = total.argmin().item()
        bank.add_expert(source=winner)
        return dict(source=winner, questions=len(ids), mean_nll=(total / len(ids)).tolist())
    finally:
        for warm in endpoints:
            for p, _, deployed in warm:
                p.set_(deployed)


def run_expansion(trainer, source, baseline, parts):
    config = settings(parts)
    correction = CORRECTIONS.get(trainer.arm)
    require(_sha(baseline / 'stages.jsonl') == scoring.MEAN_STAGES_SHA and
            _sha(source / 'stages.jsonl') == config['source_stages_sha256'], 'Wrong baseline or routing reference')
    mode = router_mode(parts)
    selective = 'S0-24' in parts
    fit_bank = not config['frozen_bank']
    model, bank, stream = trainer.model, trainer.bank, trainer.stream
    original = ComeTrainer('S0-23' if correction else 'S0-18', model, bank, stream, baseline, trainer.base_sha, trainer.gate_sha)
    if correction:
        original.utility = ExpandRouter('task')
    else:
        original.utility.requires_grad_(False)
        trainer.utility = ExpandRouter(mode) if mode else original.utility
    trainer.scaler = torch.cuda.amp.GradScaler()
    endpoints, mean = [], GroupMean()
    references = scoring._jsonl(baseline / 'stages.jsonl')
    routers = scoring._jsonl(source / 'stages.jsonl')
    for i, (task, ref, stable) in enumerate(zip(stream.tasks, references, routers, strict=True)):
        require(task == ref['stage'] == stable['stage'], 'Nonchronological study inputs')
        if correction:
            original._load(source, i, stable['checkpoint'], append=i > 0)
            model.requires_grad_(False)
            trainer.router = original.router
            trainer.utility = original.utility.requires_grad_(False)
            trainer.utility.calibrate(trainer.router, correction)
            ckpt = trainer._answer_stage(i, [], stable['checkpoint'], 5, rank=8, adapter_trainable=0,
                                         selection=None, refit=[], bank_checkpoint=ref['checkpoint'])
            continue
        train = stream.dataset(task, 'train')
        grouped = stream.groups_for(train, task, 'train')
        groups = [r['group'] for r in ref['training'] if r['epoch'] == 0]
        require(Counter(groups) == Counter(grouped.keys()), 'Wrong group order')
        training, refit, selection = [], [], None
        if fit_bank:
            if selective and i:
                selection = select_and_expand(trainer, train, endpoints)
            else:
                mean.expand(bank, None)
            mean = GroupMean()
            val = stream.dataset(task, 'val')
            training = trainer._train_groups(i, groups, train, grouped, val,
                                              stream.groups_for(val, task, 'val'), group_mean=mean)
            mean.install(model, keep_endpoint=i + 1 < len(stream.tasks))
            if selective:
                endpoints.append(mean.warm)
            original._load(source, i, stable['checkpoint'], router_only=True)
        else:
            # Identical S0-18 adapter trajectory: append only the new expert, never refit old ones.
            original._load(baseline, i, ref['checkpoint'], append=i > 0)
        trainer.router = original.router
        trained = sum(p.numel() for p in bank.trainable_parameters()) if training else 0
        model.requires_grad_(False)
        if mode:
            trainer.utility.expand(trainer.router)
            refit = trainer._train_groups(i, groups, train, grouped, None, None, refit=True)
            trainer.utility.requires_grad_(False)
        del train, grouped
        ckpt = trainer._answer_stage(i, training, stable['checkpoint'], 5, rank=8,
                                     adapter_trainable=trained, selection=selection, refit=refit,
                                     bank_checkpoint=None if fit_bank else ref['checkpoint'],
                                     utility_updates=sum(r['updates'] for r in refit))
    # Exercise strict restore against actual generated answers before accepting the run.
    trainer._load(trainer.output, i, ckpt)
    model.requires_grad_(False)
    trainer.utility.requires_grad_(False)
    final = {row['question_id']: row for row in scoring._jsonl(trainer.output / 'predictions.jsonl')
             if row['stage'] == stream.tasks[-1]}
    checked = []
    for task in stream.tasks:
        sample = next(trainer._rows(i, task))
        require(sample == final[sample['question_id']], 'Reloaded answer or route differs')
        checked.append(sample['question_id'])
    with (trainer.output / 'restore.json').open('x') as f:
        json.dump(dict(checkpoint=ckpt, matched=checked), f)
