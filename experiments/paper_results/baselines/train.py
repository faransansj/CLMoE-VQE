"""Protocol-A Vanilla/ER ports: shared native initializer, optimizer, data and scorer.

Only the task loop changes. Full-weight optimization persists across tasks; no
SCoT task vectors, prototype update, LoRA or router is constructed or invoked.
ER uses QUAD ce_buffer.py / nextqa/models/buffer_ce.py task/group quotas,
truncation, separate current/replay CE steps and the real native memory loader.
"""
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

OLD = Path('/scratch2/faransansj/ours-campaign-20261112')
TOOLS = OLD / 'repo/scripts/yonsei_dc1'
sys.path[:0] = [str(TOOLS / 'ours'), str(TOOLS)]
from ours_protocol import authenticate_readiness, require, sha256
from run_ours_vlt5 import configure, runtime_report
from run_scot_initialization_control import pretrained_proof, require_worker
from scot_protocol import ids_digest, matrix_metrics, native_flags, profile

READINESS = {'vqav2': '2ef22ed7873ae7b64050dd1f9de36953a9796e9064b06a34b23de10005f04f79',
             'nextqa': '6ef9990fb11151136e8ddecc1d8eeb7c96aa9212b9af3b4f0eda4446955cac42'}
REFERENCE_INIT = {66666: 'b82b07597bd46a91946185829d51cd203c7184ab41d14325728cd3be9e24dc0d',
                  10: '8c1d35affbcd4968ea14de34026094f8e1d8eabd73f195a5072f00c072fed5f5'}


def dump(file, value):
    with file.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def qid(row, video):
    return f"{row['video']}_{row['qid']}" if video else row['question_id']


def coverage(ids, ref):
    require(len(ids) == len(set(ids)) == ref['count'] and
            ref['ids_sha256'] in (ids_digest(ids), ids_digest([str(q) for q in ids])),
            'Native ordered question coverage differs from readiness')


def group_data(t, task, split, ready, index):
    groups = t._loader(task, split, grouped=True)
    require(set(groups) == set(ready['groups']), 'Category group mismatch')
    for group, loader in groups.items():
        if not (index and group == t.composition_test_cate):
            coverage([qid(d, t.is_nextqa) for d in loader.dataset.data],
                     ready['selection'][split][task]['groups'][group])
    return groups


def memory(t, ready, index, store, out):
    """Read only the previous task's train partition, never a held-out record into replay."""
    task = t.task_list[index - 1]
    if t.is_nextqa:
        frame = t.native.load_file(Path(ready['datasets']) / 'nextqa/Partition_Q' / f'train_{task}.csv')
        indices = list(range(len(frame)))
        random.shuffle(indices)
        rows = (frame.loc[i] for i in indices)
    else:
        rows = json.loads((Path(ready['datasets']) / 'vqa/Partition_Q' / f'karpathy_train_{task}.json').read_text())
        random.shuffle(rows)
    groups = t.native.Category_splits
    by_category = {c: g for g, cs in groups.items() for c in cs}
    quota = (t.M // index) // len(groups)
    newest = {g: [] for g in groups}
    for row in rows:
        c = int(row['bigCate']) if t.is_nextqa else t.native.ImgId_cate_map.get(row['img_id'])
        g = by_category.get(c)
        if g and not (index > 1 and g == t.composition_test_cate) and len(newest[g]) < quota:
            newest[g].append(row)
    store.append(newest)
    for prior in store:
        for records in prior.values():
            del records[quota:]
    examples = [r for g in groups for prior in store for r in prior[g]]
    require(0 < len(examples) <= t.M, 'Empty or oversized ER memory')
    # Physical serialized metadata (not region-feature bytes; those remain in the source HDF5).
    artifact = out / f'replay-{index:02d}.json'
    dump(artifact, [dict(r) if not t.is_nextqa else json.loads(r.to_json()) for r in examples])
    args = t.args
    prefix = (args, examples, t.dataset_dset_train) if t.is_nextqa else (args, t.coco_Ours, examples, t.train_dset)
    loaders = t.native.get_loader_memory(*prefix, split=args.train, mode='train', batch_size=args.batch_size,
                                         distributed=True, gpu=0, workers=args.num_workers, topk=-1,
                                         **({'task': t.task_list[index]} if t.is_nextqa else {}))
    for g, loader in loaders.items():
        require([qid(r, t.is_nextqa) for r in loader.dataset.data] ==
                [qid(r, t.is_nextqa) for prior in store for r in prior[g]], 'ER loader membership differs')
    return loaders, {'count': len(examples), 'bytes': artifact.stat().st_size, 'sha256': sha256(artifact)}


def predict(t, loader, expected):
    t.model.eval()
    answers = {}
    with torch.no_grad():
        for batch in loader:
            ids = batch['question_ids']
            preds = t.model.test_step(batch)['pred_ans']
            require(len(ids) == len(preds) and not answers.keys() & set(ids), 'Prediction coverage failure')
            answers.update(zip(ids, preds))
    coverage(list(answers), expected)
    score = float(loader.evaluator.evaluate_raw(answers)['overall'])
    require(math.isfinite(score) and 0 <= score <= 100, 'Invalid native score')
    return score, answers


def stage_test(t, ready, loaders, stage, out):
    cells = {s: {} for s in (('all','novel','seen') if t.is_composition else ('all',))}
    trace = out / f'test-{stage:02d}.jsonl.gz'
    with gzip.open(trace, 'xt') as handle:
        for j, task in enumerate(t.task_list[:stage+1]):
            scores = {}
            if task not in loaders:
                loaders[task] = {None: t._loader(task, 'test', grouped=False)}
                if t.is_composition and j:
                    loaders[task].update(t._loader(task, 'test', grouped=True))
            for group, loader in loaders[task].items():
                ref = ready['selection']['test'][task]
                score, answers = predict(t, loader, ref['all'] if group is None else ref['groups'][group])
                handle.write(json.dumps([task, group, list(answers.items())], separators=(',', ':'))+'\n')
                scores[group] = score, len(answers)
            cells['all'][task] = scores.pop(None)[0]
            if scores:
                cells['novel'][task] = scores.pop(t.composition_test_cate)[0]
                cells['seen'][task] = round(sum(x*n for x,n in scores.values())/sum(n for _,n in scores.values()), 2)
    return cells, sha256(trace)


def run(method, dataset, fold, out):
    require_worker()
    ready_path = OLD / 'a' / f'readiness-{dataset}.json'
    require(sha256(ready_path) == READINESS[dataset], 'Readiness index changed')
    ready = authenticate_readiness(ready_path)
    config = profile(ready, dataset + ('-composition' if fold else '-standard'), fold, 'full')
    config.update(method=method, memory=method == 'ER')
    require(method in ('Vanilla', 'ER'), 'Unknown baseline')
    configure(ready, out)
    native = importlib.import_module(config['module'])
    from ours_trainer import OursTrainerMixin
    # Use ONLY the shared loader method, not Ours initialization, routing or updates.
    class Trainer(native.Trainer):
        _loader = OursTrainerMixin._loader
    flags = native_flags(config, out)
    sys.argv = [config['module'], *flags]
    args = native.parse_args()
    args.world_size, args.rank, args.gpu = 1, 0, 0
    args.run_name = out.name
    require(not args.freeze and not args.from_scratch and args.load is None and not args.classifier and
            args.fp16 and args.distributed and args.gradient_accumulation_steps == 1, 'Unexpected training flags')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(0)
    torch.distributed.init_process_group(backend='nccl')
    native.args = args
    native_tasks = native.All_Q if dataset == 'nextqa' else native.All_task
    require(list(native_tasks) == config['tasks'] and native.Category_splits == ready['groups'], 'Task/group order differs')
    t = Trainer(args, native_tasks, train=True)
    t.native, t.is_nextqa, t.is_composition = native, dataset == 'nextqa', bool(fold)
    t.model = t.model.module
    del t.initial_state_dict
    t.valid_batch_size = args.valid_batch_size
    require(all(p.requires_grad for p in t.model.parameters()), 'Unexpected frozen parameters')
    proof = pretrained_proof(torch, t.model, Path(ready['model']))
    if args.seed in REFERENCE_INIT:
        require(proof['model_state_sha256_before_training'] == REFERENCE_INIT[args.seed], 'Initial whole model differs from certified run')
    r = runtime_report(ready, config)
    r.update(argv=flags, initialization=proof, readiness_sha256=sha256(ready_path),
             implementation_sha256=sha256(Path(__file__)), trainable_parameters=sum(p.numel() for p in t.model.parameters()),
             generation=t.model.generation_config.to_dict(), step_contract='all weights, train-mode dropout, native BF16 autocast/GradScaler, no merging or prototype',
             intrinsic_differences='Full-weight optimization vs frozen Ours; ER separately optimizes a matched-category old-example batch per current batch.')
    dump(out/'setup.json', r)
    # Match the comparison's persistent scaler and actual BF16 AMP (native --fp16 dispatch flag).
    scaler = torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    matrices, stages, eval_loaders, store = {}, [], {}, []
    for i, task in enumerate(native_tasks):
        start = time.monotonic()
        train = group_data(t, task, 'train', ready, i)
        val = group_data(t, task, 'val', ready, i)
        mem, receipt = memory(t, ready, i, store, out) if i and config['memory'] else ({}, {'count':0,'bytes':0})
        log = []
        for group in native.random_dic(native.Category_splits):
            if i and group == fold:
                continue
            loader, replay = train[group], mem.get(group)
            use_replay = replay is not None and len(replay.dataset) > 0
            require(not (config['memory'] and i and not use_replay), 'Missing replay for a trained group')
            n = len(loader.dataset) if t.is_nextqa else len(loader) * args.batch_size
            optim, scheduler = t.create_optimizer_and_scheduler(n * (2 if use_replay else 1))
            for epoch in range(args.epochs):
                t.model.train()
                loader.sampler.set_epoch(epoch)
                replay_it = native.cycle(replay) if use_replay else None
                loss_sum = 0.; steps = 0; updated = 0
                for batch in loader:
                    for inputs in ((batch, next(replay_it)) if use_replay else (batch,)):
                        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                            result = t.model.train_step(inputs, i, args.proto_alpha, args.proto_beta)
                            loss = result['loss']
                            require(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16 and
                                    not any(k != 'loss' and k.startswith('loss') for k in result), 'Unexpected objective or AMP')
                        v = loss.item(); require(math.isfinite(v), 'Nonfinite training loss')
                        scaler.scale(loss).backward(); scaler.unscale_(optim)
                        torch.nn.utils.clip_grad_norm_(t.model.parameters(), args.clip_grad_norm)
                        old = scaler.get_scale(); scaler.step(optim); scaler.update(); new = scaler.get_scale()
                        require(0 < new < float('inf'), 'Nonfinite scaler'); advanced = new >= old
                        if advanced:
                            scheduler.step(); updated += 1
                        optim.zero_grad(set_to_none=True)
                        loss_sum += v; steps += 1
                        del loss, result
                require(updated > 0 and steps == len(loader)*(2 if use_replay else 1), 'Missing real updates')
                score, _ = predict(t, val[group], ready['selection']['val'][task]['groups'][group])
                log.append(dict(group=group, epoch=epoch, current=len(loader.dataset), replay=len(replay.dataset) if use_replay else 0,
                                steps=steps, updates=updated, loss=loss_sum/steps, val=score))
                print('BASELINE_EPOCH', task, log[-1], flush=True)
            del optim, scheduler
        ck = out / f'stage-{i:02d}.pth'
        with ck.open('xb') as handle:
            torch.save(t.model.state_dict(), handle)
        cells, trace_sha = stage_test(t, ready, eval_loaders, i, out)
        for subset,row in cells.items():
            matrices.setdefault(subset, {})[task] = row
        stage = dict(task=task, checkpoint=ck.name, checkpoint_bytes=ck.stat().st_size, checkpoint_sha256=sha256(ck),
                     trace_sha256=trace_sha, cells=cells, replay=receipt, epochs=log, wall_seconds=time.monotonic()-start)
        dump(out/f'stage-{i:02d}.json', stage); stages.append(stage)
        del train, val, mem
    metrics = {s: matrix_metrics(m, native_tasks, exclude_first=s!='all') for s,m in matrices.items()}
    # Independently reconstruct final predictions from a strict checkpoint reload.
    state = torch.load(ck, map_location='cpu'); t.model.load_state_dict(state, strict=True); del state
    reload_out = out/'reload'; reload_out.mkdir()
    reread,_ = stage_test(t, ready, eval_loaders, i, reload_out)
    require(reread == stages[-1]['cells'], 'Strict reload score mismatch')
    with gzip.open(out/f'test-{i:02d}.jsonl.gz','rb') as a, gzip.open(reload_out/f'test-{i:02d}.jsonl.gz','rb') as b:
        for x in a:
            require(x == b.readline(), 'Reload prediction mismatch')
        require(not b.read(1), 'Excess reload predictions')
    dump(out/'complete.json', dict(complete=True, dataset=dataset, method=method, fold=fold, seed=args.seed, tasks=config['tasks'],
         matrices=matrices, metrics=metrics, profile=config, stage_sha256={f'stage-{k:02d}.json':sha256(out/f'stage-{k:02d}.json') for k in range(len(stages))},
         setup_sha256=sha256(out/'setup.json'), peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
         started_at=r['started_at'], ended_at=time.time(), job=os.environ['SLURM_JOB_ID'], strict_reload=True))
    print('BASELINE_CONTROLLED_COMPLETE', out.name, flush=True)


if __name__ == '__main__':
    method, dataset, label, output = sys.argv[1:]
    out = Path(output).resolve(); out.mkdir()
    try:
        run(method, dataset, None if label == 'std' else label, out)
    except BaseException:
        dump(out/'failure.json', {'job': os.environ.get('SLURM_JOB_ID'), 'traceback': traceback.format_exc()})
        raise
