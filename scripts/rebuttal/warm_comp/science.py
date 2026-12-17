"""Single-rank science worker for the warm_comp operator. Never invoked by staging."""
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys

from run import SEALED, checksum, dependencies, identity, need, profile


def check_target(t, cfg):
    need(not t.decoder_cross_o and t.is_composition and t.task_list == cfg['tasks'] and
         t.composition_test_cate == cfg['fold'] and len(t.bank.projections) == 72 and
         all(n.endswith(('.q', '.v')) and (proj.rank, proj.alpha) == (8, 16)
             for n, proj in t.bank.projections.items()), 'Expected exactly 72 Q/V targets, no O')
    a = t.args
    need((a.optim, a.lr, a.batch_size, a.valid_batch_size, a.fp16, a.epochs, a.seed, a.clip_grad_norm,
          a.warmup_ratio, a.gradient_accumulation_steps, a.memory, a.from_scratch, a.train_topk, a.valid_topk) ==
         ('adamw', 0.001, 80, 100, True, 3, 6666, 5, 0.1, 1, False, False, -1, -1), 'Wrong native training contract')


def train(p, ready, cfg, out):
    import torch
    import nextqa_ours as entry
    snap = out/'snap'; snap.mkdir()
    argv = ['nextqa_ours', *p.ours_flags(cfg, snap)]
    build = entry.build_trainer
    history, epochs, updates, labels = [], {}, {}, {}

    def observe(*a, **kw):
        t = build(*a, **kw); check_target(t, cfg)
        load, optimizer, forward, evaluate = t._loader, t.create_optimizer_and_scheduler, t.model.train_step, t.evaluate_stage
        def groups(task, split, *, grouped):
            result = load(task, split, grouped=grouped)
            if grouped and split in ('train', 'val'):
                for group, loader in result.items():
                    proof = p.population(ready, split, task, group)
                    ids = [f"{r['video']}_{r['qid']}" for r in loader.dataset.data]
                    need(len(ids) == proof['count'] and p.digest(ids) == proof['ids_sha256'], f'Wrong population {split}/{task}/{group}')
                    if split == 'train':
                        labels[id(loader)] = (task, group)
            return result
        def opt(*args, **kwargs):
            o, s = optimizer(*args, **kwargs)
            tg = labels[id(t.train_loader_cate)]; key = ':'.join(tg)
            need(tg in p.parts(cfg['fold'], 'train') and key not in updates and type(o).__name__ == 'AdamW' and
                 all(lr == 0.001 for lr in s.base_lrs), 'Wrong optimizer or group: '+key)
            active = set(map(id, t.bank._expert_parameters(t.bank.num_experts-1)))
            need(active == {id(v) for v in t.model.parameters() if v.requires_grad}, 'Backbone or past expert is trainable')
            rates = updates[key] = []
            def before_step(*unused):
                if not rates:
                    need(all(v.grad is None for v in t.model.parameters() if not v.requires_grad), 'Gradient on frozen backbone')
                rates.append([g['lr'] for g in o.param_groups])
            o.register_step_pre_hook(before_step)
            if len(updates) == 1:
                def first_completed(*unused):
                    if len(rates) == 1:
                        torch.cuda.synchronize()
                        print(f'FIRST_OPTIMIZER_STEP_COMPLETED {key}', flush=True)
                o.register_step_post_hook(first_completed)
            return o, s
        def observe_forward(batch, *args, **kwargs):
            task, group = labels[id(t.train_loader_cate)]
            key = f'{task}:{group}:{t.train_loader_cate.sampler.epoch}'
            counts = epochs.setdefault(key, [0, 0]); counts[0] += len(batch['question_ids']); counts[1] += 1
            need(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16, 'Training is not BF16')
            result = forward(batch, *args, **kwargs)
            need(torch.isfinite(result['loss']).all().item(), 'Nonfinite loss')
            return result
        def observe_eval(stage, **kwargs):
            result = evaluate(stage, **kwargs)
            need(stage == len(history) and result['split'] == 'test', 'Nonchronological native evaluation')
            history.append(result)
            return result
        t._loader, t.create_optimizer_and_scheduler = groups, opt
        t.model.train_step, t.evaluate_stage = observe_forward, observe_eval
        return t
    entry.build_trainer = observe
    sys.argv = argv.copy(); entry.main()
    expected = list(p.parts(cfg['fold'], 'train'))
    need(len(history) == 8 and len(epochs) == 99 and set(updates) == {':'.join(tg) for tg in expected}, 'Missing full trajectory')
    for task, group in expected:
        n = p.population(ready, 'train', task, group)['count']; batches = math.ceil(n/80)
        need(all(epochs[f'{task}:{group}:{epoch}'] == [n, batches] for epoch in range(3)) and
             len(updates[f'{task}:{group}']) == 3*batches, 'Incomplete three-pass budget: '+task+':'+group)
    names = ['ours_final.pth', *(f'ours_stage_{i:02}_{t}.pth' for i,t in enumerate(p.TASKS))]
    p.publish(out/'training.json', dict(profile=cfg, native_train_argv=argv, history=history, epoch_counts=epochs,
                                       optimizer_lrs=updates, gpu=torch.cuda.get_device_name(), uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                                       checkpoints={f:checksum(snap/f) for f in names},
                                       receipts={i:checksum(snap/f'warm_init_{i:02}.json') for i in range(8)}))


def load_stage(t, tr, out, tasks, i, final=False):
    name = 'ours_final.pth' if final else f'ours_stage_{i:02}_{tasks[i]}.pth'
    ck = out/'snap'/name
    need(checksum(ck) == tr['checkpoints'][name], 'Changed bank '+name)
    meta = t.load_stage(ck)
    need(meta['idx'] == i and t.bank.num_experts == i+1 and meta.get('target_profile', 'qv') == 'qv', 'Wrong Q/V stage')
    return tr['checkpoints'][name]


def inheritance(p, t, tr, out, i, previous):
    from previous_qv import tensor_digest
    path = out/'snap'/f'warm_init_{i:02}.json'; r = p.read(path)
    need(checksum(path) == tr['receipts'][str(i)] and r['stage'] == i and r['source_stage'] == (i-1 if i else None) and
         r['older_frozen'] and r['independent_storage'] is bool(i) and r['targets'].keys() == t.bank.projections.keys(), 'Not Warm Q/V')
    current = {}
    for n, v in t.bank.projections.items():
        for key in 'AB':
            chain = [tensor_digest(x) for x in getattr(v, key)]; ancestor = previous.get((n,key), [])
            row = r['targets'][n][key]
            need(chain[:-1] == ancestor and row['source'] == (ancestor[-1] if i else None) and
                 row['initialized'] == (ancestor[-1] if i else row['allocated']), 'Wrong Warm Q/V inheritance: '+n)
            current[n,key] = chain
    return current


def evaluate(p, phase, ready, cfg, out):
    from reload_ours_vlt5 import build_evaluator
    from calibrate import DecisionEngine
    from scoring import align, freeze, loaders, score_stage, validate
    tr = p.read(out/'training.json'); tasks = p.TASKS; fold = cfg['fold']
    need(tr['profile'] == cfg and tr['native_train_argv'] == ['nextqa_ours', *p.ours_flags(cfg,out/'snap')], 'Wrong training flags')
    t = build_evaluator(ready, dict(profile=cfg, native_train_argv=['nextqa_ours', *p.ours_flags(cfg,out/('scratch-'+phase))]), out)
    check_target(t,cfg); gen = t.model.generation_config.to_dict()
    need(not t.model.training and not t.model.config.classifier and not gen['do_sample'] and gen['num_beams'] == 1 and
         gen['max_length'] == 20 and gen['eos_token_id'] == 1, 'Wrong native generation')
    if phase == 'validate':
        final = load_stage(t,tr,out,tasks,7,final=True)
        need(t.evaluate_stage(7, split='test') == tr['history'][-1], 'Strict final prediction/score reload differs')
        p.publish(out/'strict-reload.json', dict(exact=True, checkpoint_sha256=final))
        stage = load_stage(t,tr,out,tasks,7)
        validate(t,ready,cfg,out,gen,stage)  # fold-eligible validation only, including the CW anchor
        return
    val = p.read(out/'validation-selection.json'); p.verify_selection(val)
    need(val['split'] == 'val' and val['fold'] == fold and val['generation'] == gen and
         val['training_sha256'] == checksum(out/'training.json') and val['decisions_sha256'] == checksum(out/'val-decisions.jsonl.gz') and
         val['checkpoint_sha256'] == tr['checkpoints']['ours_stage_07_CH.pth'], 'Changed calibration lock')
    engine = DecisionEngine(gen); winner = val['chosen']; rule = (winner['g'],winner['lam'],winner['tau'])
    matrices = {policy:{panel:{} for panel in p.LABELS} for policy in ('hard', 'cal')}
    stages = []; prev = {}
    for i, stage in enumerate(tasks):
        ck = load_stage(t,tr,out,tasks,i); prev = inheritance(p,t,tr,out,i,prev)
        trace = out / f'decisions-{i:02}.jsonl.gz'; digest = freeze(t,ready,fold,'test',i,trace)
        pred = out / f'predictions-{i:02}.jsonl.gz'
        with gzip.open(pred, 'xt', compresslevel=1) as stream:
            def parts():
                for task, group, loader, recs in align(trace,loaders(t,fold,'test',i)):
                    panel = 'all' if group is None else 'novel' if group == fold else 'seen'
                    for rec in recs:
                        expert, answer, _ = engine.decide(engine.checked(rec), *rule)
                        stream.write(json.dumps(dict(fold=fold,stage=i,task=task,group=group,panel=panel,question_id=rec[0],
                                                     top1=rec[2],calibrated=answer,top1_expert=rec[1],calibrated_expert=expert),
                                                ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                    yield task, group, loader, recs
            scores, proof = score_stage(parts(),engine,rule,fold,tr['history'][i])
        stages.append(dict(stage=i, task=stage, checkpoint_sha256=ck, trace_sha256=digest, predictions_sha256=checksum(pred),parts=proof))
        for policy, panels in scores.items():
            for panel, vals in panels.items():
                matrices[policy][panel][stage] = vals
        print('WARM_QV_TEST_STAGE', fold, i, stage, scores, flush=True)
    p.cells_from(matrices)
    with (out/'matrix.csv').open('x', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(('fold','policy','panel','training_stage','evaluated_task','native_score'))
        for policy, panels in matrices.items():
            for panel, matrix in panels.items():
                for stage, row in matrix.items():
                    writer.writerows((fold,policy,panel,stage,task,score) for task,score in row.items())
    p.publish(out/'evaluation.json', dict(fold=fold, matrices=matrices, stages=stages, hard_stage_parity=True,
                                         selection_sha256=checksum(out/'validation-selection.json')))


def main():
    phase, src, dest, fold = sys.argv[1:]
    assets = Path(src); out = Path(dest)
    need(assets == SEALED and out.resolve() == out and out.parent.parent.name == 'task1a_warm_comp' and out.name == fold,
         'Worker must belong to the new 1A scope')
    p = dependencies(assets)
    from campaign import assigned_host
    from worker import configure_private
    assigned_host()
    marker = p.read(out.parent/'attempt.json'); cfg = profile(p, fold)
    need(marker == identity(out.parent.name) and p.read(out/'population.json')['profile'] == cfg and
         p.read(out/'launch-admission.json')['device']['uuid'] == os.environ['CUDA_VISIBLE_DEVICES'], 'Unadmitted worker')
    import torch
    import transformers
    need(sys.executable == str(assets/'python/bin/python3.10') and os.environ['WORLD_SIZE'] == '1' and os.environ['LOCAL_RANK'] == '0' and
         torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA L40S' and torch.cuda.is_bf16_supported() and
         torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Wrong worker device, precision or environment')
    p.pinned_environment(); ready = p.relocated(assets, out/'inputs'); configure_private(ready, out)
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: amp(*a, **{**kw, 'dtype': torch.bfloat16})
    if phase == 'train':
        train(p,ready,cfg,out)
    else:
        need(phase in ('validate','test'), 'Invalid phase'); evaluate(p,phase,ready,cfg,out)


if __name__ == '__main__':
    main()
