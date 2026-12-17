"""One real torchrun worker. The approved frozen trainer owns all updates and scoring."""
import math
import os
from pathlib import Path
import platform
import sys

from protocol import (METHOD, TASKS, TARGET, digest, flags, parts, pinned_environment, population, profile,
                      publish, read, relocated, require, sha)
from reload_ours_vlt5 import build_evaluator
from run_ours_vlt5 import configure


def configure_private(ready, out):
    configure(ready, out)
    import nltk
    # The native module appends its adjacent archives; never resolve WordNet from a host user's cache first.
    nltk.data.path[:] = [ready['nltk_data'], str(Path(ready['code'])/'VL-T5/nextqa/nltk_data')]


def native_setup(assets, out, fold):
    import torch
    import transformers
    require(os.environ['WORLD_SIZE'] == '1' and os.environ['LOCAL_RANK'] == '0' and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'One BF16 GPU required')
    require(torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Incompatible pinned runtime')
    require(torch.cuda.get_device_name(0) == 'NVIDIA L40S', 'Require assigned L40S')
    ready = relocated(assets, out)
    cfg = profile(ready, fold)
    pinned_environment()
    configure_private(ready, out)
    # The native modules bind this object at import time (the --fp16 switch selects AMP).
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: amp(*a, **{**kw, 'dtype':torch.bfloat16})
    return ready, cfg


def targets(t):
    expected = {f'{side}.block.{i}.layer.{j}.{att}.{proj}' for i in range(12)
                for side,j,att,projs in [('encoder',0,'SelfAttention','qv'),('decoder',0,'SelfAttention','qv'),
                                         ('decoder',1,'EncDecAttention','qvo')] for proj in projs}
    require(set(t.bank.projections) == expected and t.decoder_cross_o and t.is_composition, 'Wrong 84 projections or training split')


def train(ready, cfg, out):
    import torch
    import nextqa_ours as entry
    snap = out/'snap'
    snap.mkdir()
    argv = ['nextqa_ours', *flags(cfg,snap)]
    counts, schedules, grads, history = {}, {}, {}, []
    native_build = entry.build_trainer
    def observe(*a, **kw):
        t = native_build(*a, **kw)
        targets(t)
        require(t.task_list == TASKS and t.composition_test_cate == cfg['fold'], 'Wrong fold/order')
        load, optimizer, forward, evaluate = t._loader, t.create_optimizer_and_scheduler, t.model.train_step, t.evaluate_stage
        loaders = {}
        def load_groups(task, split, *, grouped):
            result = load(task, split, grouped=grouped)
            if split in ('train','val') and grouped:
                for group, loader in result.items():
                    ids = [str(row['video'])+'_'+str(row['qid']) for row in loader.dataset.data]
                    proof = population(ready,split,task,group)
                    require(len(ids) == proof['count'] and digest(ids) == proof['ids_sha256'], f'Changed native {split}/{task}/{group}')
                    if split == 'train':
                        loaders[id(loader)] = task, group
            return result
        def observed_optimizer(*args, **kwargs):
            opt,sched = optimizer(*args, **kwargs)
            task,group = loaders[id(t.train_loader_cate)]
            key = task+':'+group
            require((task,group) in parts(cfg['fold'],'train') and key not in schedules and
                    all(rate == .001 for rate in sched.base_lrs), 'Wrong training group/base LR: '+key)
            schedules[key] = []
            def before_step(*unused):
                schedules[key].append([p['lr'] for p in opt.param_groups])
                if key not in grads:
                    active = t.bank.num_experts-1
                    require(all(p.requires_grad or p.grad is None for p in t.model.parameters()), 'Frozen parameter received gradient')
                    norms = {n:float(p.B[active].grad.detach().float().norm()) for n,p in t.bank.projections.items() if n.endswith('.o')}
                    require(len(norms) == 12 and all(math.isfinite(x) and x > 0 for x in norms.values()), 'Inactive cross-O branch: '+key)
                    grads[key] = norms
            opt.register_step_pre_hook(before_step)
            if len(schedules) == 1:
                def first_return(*unused):
                    if len(schedules[key]) == 1:
                        require(task == 'CW' and t.bank.num_experts == 1, 'First update is not CW')
                        torch.cuda.synchronize()
                        receipt = out/'first-optimizer-step.json'
                        tmp = receipt.with_suffix('.pending')
                        publish(tmp,dict(campaign=METHOD,fold=cfg['fold'],task=task,stage=0,group=group,
                                         completed_optimizer_steps=1,device_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                                         population_sha256=sha(out/'population.json')))
                        tmp.rename(receipt)
                opt.register_step_post_hook(first_return)
            return opt,sched
        def observed_forward(batch,*args, **kwargs):
            task,group = loaders[id(t.train_loader_cate)]
            epoch = t.train_loader_cate.sampler.epoch
            key = f'{task}:{group}:{epoch}'
            row = counts.setdefault(key, [0,0])
            row[0] += len(batch['question_ids']); row[1] += 1
            require(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16, 'Missing BF16 training')
            result = forward(batch,*args, **kwargs)
            require(torch.isfinite(result['loss']).all().item(), 'Nonfinite training loss')
            return result
        def observed_eval(stage, **kw):
            result = evaluate(stage, **kw)
            require(stage == len(history) and result['split'] == 'test', 'Wrong chronological evaluation')
            history.append(result)
            return result
        t._loader, t.create_optimizer_and_scheduler = load_groups, observed_optimizer
        t.model.train_step, t.evaluate_stage = observed_forward, observed_eval
        return t
    entry.build_trainer = observe
    sys.argv = argv.copy()
    entry.main()
    expected = list(parts(cfg['fold'],'train'))
    require(set(schedules) == set(grads) == {t+':'+g for t,g in expected} and len(history) == len(TASKS), 'Incomplete trained tasks/groups')
    require(len(counts) == len(expected)*3, 'Wrong number of training epochs')
    for t,g in expected:
        n = population(ready,'train',t,g)['count']; batches = math.ceil(n/80)
        for epoch in range(3):
            require(counts[f'{t}:{g}:{epoch}'] == [n,batches], 'Capped/skipped native data')
        require(len(schedules[t+':'+g]) == 3*batches, 'Skipped optimizer update')
    checks = [f'ours_stage_{i:02}_{t}.pth' for i,t in enumerate(TASKS)] + ['ours_final.pth']
    publish(out/'training.json', dict(profile=cfg,native_train_argv=argv,history=history,epochs=counts,optimizer_lrs=schedules,
            cross_o_gradients=grads,checkpoints={f:sha(snap/f) for f in checks},
            warm_receipts={f'warm_init_{i:02}.json':sha(snap/f'warm_init_{i:02}.json') for i in range(len(TASKS))},
            hostname=platform.node(),device_uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu=torch.cuda.get_device_name(),
            python=platform.python_version(),torch=torch.__version__,env_freeze=pinned_environment()))


def strict_stage(t, tr, out, i, *, final=False):
    name = 'ours_final.pth' if final else f'ours_stage_{i:02}_{TASKS[i]}.pth'
    path = out/'snap'/name
    require(sha(path) == tr['checkpoints'][name], 'Changed trained checkpoint: '+name)
    meta = t.load_stage(path)
    require(meta['idx'] == i and t.bank.num_experts == i+1 and meta['target_profile'] == TARGET, 'Wrong checkpoint stage/profile')
    return tr['checkpoints'][name]


def audit_inheritance(t, tr, out, i, prev):
    from warm_decoder_cross_o import tensor_digest
    name = f'warm_init_{i:02}.json'
    require(sha(out/'snap'/name) == tr['warm_receipts'][name], 'Changed expansion receipt')
    receipt = read(out/'snap'/name)
    require(receipt['stage'] == i and receipt['source_stage'] == (i-1 if i else None) and receipt['older_frozen'] and
            receipt['independent_storage'] is bool(i) and receipt['targets'].keys() == t.bank.projections.keys(), 'Wrong inheritance contract')
    current = {}
    for name,p in t.bank.projections.items():
        for f in 'AB':
            chain = [tensor_digest(x) for x in getattr(p,f)]
            r = receipt['targets'][name][f]
            ancestor = prev.get((name,f), [])
            require(chain[:-1] == ancestor and r['source'] == (ancestor[-1] if ancestor else None) and
                    r['initialized'] == (ancestor[-1] if ancestor else r['allocated']), 'Warm/frozen factor differs: '+name)
            current[name,f] = chain
    for name, bank in t.bank.modules.items():
        for key in bank[i].state_dict():
            chain = [tensor_digest(m.state_dict()[key]) for m in bank]
            ancestor = prev.get((name,key), [])
            require(chain[:-1] == ancestor and (not i or receipt['visual_initialized'][name+'.'+key] == ancestor[-1]), 'Changed frozen visual branch')
            current[name,key] = chain
    return current


def evaluator(ready,cfg,out,phase):
    tr = read(out/'training.json')
    require(tr['profile'] == cfg and tr['native_train_argv'] == ['nextqa_ours',*flags(cfg,out/'snap')], 'Wrong training provenance')
    t = build_evaluator(ready,dict(profile=cfg,native_train_argv=['nextqa_ours',*flags(cfg,out/('scratch-'+phase))]),out)
    targets(t)
    require(not t.model.training and not t.model.config.classifier and t.composition_test_cate == cfg['fold'], 'Wrong evaluator')
    gen = t.model.generation_config.to_dict()
    require(not gen['do_sample'] and gen['num_beams'] == 1 and gen['max_length'] == 20 and gen['eos_token_id'] == 1, 'Changed native generation')
    return t,tr,gen


def run(phase, assets, out, fold):
    ready,cfg = native_setup(assets,out,fold)
    if phase == 'train':
        train(ready,cfg,out)
    else:
        from scoring import validate, test
        t,tr,gen = evaluator(ready,cfg,out,phase)
        if phase == 'validate':
            ck = strict_stage(t,tr,out,7,final=True)
            actual = t.evaluate_stage(7,split='test')
            require(actual == tr['history'][-1], 'Fresh final reload differs in scores, routes, IDs or predictions')
            publish(out/'strict-reload.json', dict(exact=True,checkpoint_sha256=ck,result_sha256=digest(actual)))
            stage_sha = strict_stage(t,tr,out,7)
            validate(t,ready,cfg,out,gen,stage_sha)
        else:
            test(t,tr,ready,cfg,out,gen)
