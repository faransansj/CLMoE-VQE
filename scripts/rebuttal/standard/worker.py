"""Single-rank L40S phase; use standard.py for fresh, disjoint workspaces."""
from collections import Counter
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import socket
import sys

from standard import REPO, emit, host, need, paths, pinned, read, sha, write_csv


def train(ready, spec, out, hardware):
    import torch
    from scot_protocol import ids_digest
    cfg = spec['profile']
    tasks = cfg['tasks']
    run = out/'run'
    snap = run/'snap'
    entry = importlib.import_module(cfg['module'])
    native_build = entry.build_trainer
    epochs, streams, schedules, loaders, history, grad_norms = {}, {}, {}, {}, [], {}

    def observed(*args, **kwargs):
        t = native_build(*args, **kwargs)
        need(list(t.task_list)==tasks and not t.is_composition and not t.args.memory and t.args.seed==cfg['seed'] and t.args.lr==cfg['lr'], 'Wrong native training condition')
        outputs = {key for key in t.bank.projections if key.endswith('.o')}
        wanted = {f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)} if spec['arm']=='qv_o' else set()
        need(outputs==wanted and len(t.bank.projections)==72+len(outputs), 'Wrong target projections')
        load, optim, step, forward, evaluate = t._loader, t.create_optimizer_and_scheduler, t.train_step, t.model.train_step, t.evaluate_stage

        def group_load(task, split, *, grouped):
            lds = load(task,split,grouped=grouped)
            if split=='train':
                need(grouped and lds.keys()==ready['groups'].keys(), 'Missing training groups')
                for group, ld in lds.items():
                    expected = ready['selection']['train'][task]['groups'][group]
                    ids = [str(x['video'])+'_'+str(x['qid']) if t.is_nextqa else x['question_id'] for x in ld.dataset.data]
                    need(len(ids)==expected['count'] and ids_digest(ids)==expected['ids_sha256'], 'Wrong train population: '+task+'/'+group)
                    loaders[id(ld)] = (task,group)
            return lds

        def optimizer(*a, **kw):
            opt, sched = optim(*a, **kw)
            name = ':'.join(loaders[id(t.train_loader_cate)])
            need(name not in schedules and all(rate==cfg['lr'] for rate in sched.base_lrs), 'Changed base LR or repeated group')
            rates = schedules[name] = []
            def observe_step(*unused):
                rates.append([group['lr'] for group in opt.param_groups])
                if outputs and name not in grad_norms:
                    norms = {n:float(t.bank.projections[n].B[-1].grad.detach().float().norm()) for n in sorted(outputs)}
                    need(all(math.isfinite(x) for x in norms.values()) and any(x>0 for x in norms.values()), 'Inactive/nonfinite decoder cross-O gradients')
                    grad_norms[name] = norms
            opt.register_step_pre_hook(observe_step)
            return opt, sched

        def batch(b,*a,**kw):
            ld = t.train_loader_cate
            key = ':'.join([*loaders[id(ld)],str(ld.sampler.epoch)])
            if key not in epochs:
                epochs[key] = dict(rows=0,batches=0)
                streams[key] = hashlib.sha256(),hashlib.sha256()
            ids = list(map(str,b['question_ids']))
            epochs[key]['rows'] += len(ids)
            epochs[key]['batches'] += 1
            streams[key][0].update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
            need('target_ids' in b, 'Native target tokens missing')
            for field in ('target_ids','scores'):
                if field in b and torch.is_tensor(b[field]):
                    streams[key][1].update(b[field].contiguous().numpy().tobytes())
            return step(b,*a,**kw)

        def checked_forward(*a,**kw):
            need(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype()==torch.bfloat16, 'Not a BF16 training forward')
            result = forward(*a,**kw)
            need(torch.isfinite(result['loss']).all().item(), 'Nonfinite loss')
            return result

        def stage(i, **kw):
            result = evaluate(i,**kw)
            history.append(dict(args=[i],kwargs=kw,result=result))
            return result
        t._loader, t.create_optimizer_and_scheduler, t.train_step, t.model.train_step, t.evaluate_stage = group_load, optimizer, batch, checked_forward, stage
        return t

    entry.build_trainer = observed
    argv = spec['native_train_argv']
    sys.argv = argv.copy()
    entry.main()
    for task in tasks:
        for group in ready['groups']:
            n = ready['selection']['train'][task]['groups'][group]['count']
            for i in range(3):
                key = f'{task}:{group}:{i}'
                need(epochs[key]==dict(rows=n,batches=math.ceil(n/80)), 'Incomplete training stream: '+key)
                epochs[key].update(ids_sha256=streams[key][0].hexdigest(),targets_sha256=streams[key][1].hexdigest())
            need(schedules[task+':'+group], 'No recorded optimizer updates')
    need(len(schedules)==len(tasks)*5 and len(epochs)==len(tasks)*15, 'Incomplete standard schedule')
    emit(run/'controls.json',dict(ordered_epochs=list(epochs),epochs=epochs,optimizer_lrs=schedules))
    if grad_norms:
        emit(run/'cross_o_gradients.json',grad_norms)
    files = [snap/f'ours_stage_{i:02d}_{t}.pth' for i,t in enumerate(tasks)] + [snap/'ours_final.pth']
    for i in range(len(tasks)):
        receipt = read(snap/f'warm_init_{i:02d}.json')
        need(receipt['stage']==i and receipt['source_stage']==(i-1 if i else None) and receipt['older_frozen'] and receipt['independent_storage']==bool(i) and len(receipt['targets'])==(84 if spec['arm']=='qv_o' else 72), 'Incomplete warm expansion')
    emit(run/'provenance.json',dict(ok=True,profile=cfg,native_train_argv=argv,evaluation_rows=history,**hardware,source_files_sha256=ready['files_sha256'],model_files_sha256=ready['model_files_sha256'],checkpoint_writes=[dict(path=str(p),sha256=sha(p)) for p in files],controls_sha256=sha(run/'controls.json')))


def evaluate(ready, spec, out, phase, hw):
    from bank_inputs import freeze_validation, validation_loaders
    from calibrate import DecisionEngine, Grid, RULES
    from decode import paired_batch
    from reload_ours_vlt5 import build_evaluator
    from run_bank import loader_groups
    from scot_protocol import selected_ids
    from scot_protocol import matrix_metrics
    import torch

    cfg = spec['profile']
    tasks = cfg['tasks']
    run = out/'run'
    p = read(run/'provenance.json')
    argv = p['native_train_argv'].copy()
    argv[argv.index('--output')+1] = str(out/f'reload-{phase}')
    t = build_evaluator(ready,dict(profile=cfg,native_train_argv=argv),out)
    gen = t.model.generation_config.to_dict()
    need(not t.model.training and not t.model.config.classifier and not gen['do_sample'] and gen['num_beams']==1 and not t.is_composition, 'Nonstandard decode')
    need(p['profile']==cfg and p['ok'], 'Training provenance mismatch')
    bank = dict(profile=cfg,generation_config=gen)
    engine = DecisionEngine(gen)
    hashes = {Path(x['path']).name:x['sha256'] for x in p['checkpoint_writes']}

    def load(i):
        ck = run/'snap'/f'ours_stage_{i:02d}_{tasks[i]}.pth'
        meta = t.load_stage(pinned(ck,hashes[ck.name]))
        need(meta['idx']==i and t.bank.num_experts==i+1, 'Invalid stage-bank size')
        return hashes[ck.name]

    selection = out/'validation-selection.json'
    if phase=='validate':
        ck = load(len(tasks)-1)
        test_ids = {str(q) for tname in tasks for q in ready['selection']['test'][tname]['all']['ids']}
        test_ref_videos = set(read(Path(ready['datasets'])/'nextqa/add_reference_answer_test.json')) if cfg['dataset']=='nextqa' else set()
        freeze_validation(t,ready,bank,out)
        grid = Grid(engine)
        vf = out/'val-decisions.jsonl.gz'
        with gzip.open(vf,'rt') as f:
            for task,group,ld in validation_loaders(t,ready,bank):
                name,g,records = json.loads(next(f))
                need((task,group)==(name,g), 'Misaligned validation trace')
                ids = {str(r[0]) for r in records}
                need(ids.isdisjoint(test_ids) and (not test_ref_videos or {q.split('_')[0] for q in ids}.isdisjoint(test_ref_videos)), 'Test IDs or test reference answers overlap calibration population')
                grid.add(task,ld,records,[engine.checked(r) for r in records])
            need(not f.read(1), 'Extra validation records')
        rows,chosen = grid.finish(tasks)
        need(len(rows)==len(RULES)==85, 'Wrong calibration grid')
        emit(selection, dict(split='val',stage=len(tasks)-1,checkpoint_sha256=ck,n=grid.n,chosen=chosen,grid=rows,trace_sha256=sha(vf),generation_config=gen,**hw))
        return

    val = read(selection)
    pinned(out/'val-decisions.jsonl.gz',val['trace_sha256'])
    need(val['checkpoint_sha256']==hashes[f'ours_stage_{len(tasks)-1:02d}_{tasks[-1]}.pth'] and gen==val['generation_config'], 'Wrong frozen final validation policy')
    rule = [val['chosen'][k] for k in ('g','lam','tau')]
    matrices = {k:{} for k in ('top1','calibrated')}
    archived_parity, final_dcdb, traces = {}, {}, {}
    for i,last in enumerate(tasks):
        load(i)
        old, = [r['result'] for r in p['evaluation_rows'] if r['args']==[i] and r['kwargs'].get('split','test')=='test']
        # For archive reuse the historical GPU is not the test GPU. Compare the paired
        # decoder to an independent L40S native pass; disclose any historical drift.
        hist = t.evaluate_stage(i,split='test') if spec['archive'] else old
        archived_parity[last] = dict(answers=hist['predictions']==old['predictions'], scores=hist['scores']==old['scores'])
        for mat in matrices.values():
            mat[last] = {}
        trace = out/f'predictions-stage-{i:02d}.jsonl.gz'
        with gzip.open(trace,'xt',compresslevel=1) as f:
            for name,group,ld in loader_groups(t,i):
                need(group is None,'Unexpected standard test group')
                answers = {k:{} for k in matrices}
                routes = []
                for batch in ld:
                    blind = {k:batch[k] for k in ('input_ids','vis_feats','boxes')}
                    decisions = paired_batch(t.model,t.bank,t.router,blind)
                    ids = batch['question_ids']
                    need(len(ids)==len(decisions),'Lost native questions')
                    for q,decision in zip(ids,decisions):
                        expert,cal,used = engine.decide(engine.checked([q,*decision]),*rule)
                        first,answer = decision[:2]
                        need(q not in answers['top1'], 'Duplicate question')
                        answers['top1'][q], answers['calibrated'][q] = answer,cal
                        routes.append(str(first))
                        f.write(json.dumps(dict(task=name,id=q,top1=answer,calibrated=cal,first=first,selected=expert,second_call=used),allow_nan=False)+'\n')
                ids = list(map(str,answers['top1']))
                need(ids==hist['question_ids'][name]==list(map(str,selected_ids(ready,name,'all',None,'full'))) and Counter(routes)==hist['routing'][name] and all(hist['predictions'][str(q)]==a for q,a in answers['top1'].items()), 'Top-1 ordered prediction/routing parity failed')
                for k,preds in answers.items():
                    matrices[k][last][name] = float(ld.evaluator.evaluate_raw(preds)['overall'])
                    if i==len(tasks)-1 and name in ('DC','DB'):
                        final_dcdb.setdefault(k,{})[name] = preds
                need(matrices['top1'][last][name]==hist['scores'][name], 'Native top-1 scorer mismatch')
        traces[trace.name] = sha(trace)
    metrics = {}
    for k,mat in matrices.items():
        m = matrix_metrics(mat,tasks)
        metrics[k] = {f'AP_{len(tasks)}':m['AP'], 'Acquisition':sum(mat[t][t] for t in tasks)/len(tasks),'Forgetting':m['Forget'],'BWT':m['BWT']}
        if cfg['dataset']=='nextqa':
            metrics[k]['AP_7'] = sum(mat[tasks[-1]][t] for t in tasks if t!='DB')/7
    if final_dcdb:
        sys.path.append(str(REPO/'experiments/paper_results/scripts'))
        from rescore_nextqa_dc_db import annotations, result
        archive = REPO/'artifacts/yonsei-dc1/scot-remaining/next-oe-a83f8f5.tar.gz'
        pinned(archive, '16427895759bfd47639ad04e067b83d175c66281c411eeefef84ffd5c888b866')
        refs = annotations()
        sensitivity = {}
        for k,preds in final_dcdb.items():
            need(all(preds[t].keys()==refs[t].keys() for t in refs),'Incomplete DC/DB sensitivity population')
            last = matrices[k][tasks[-1]]
            row = result(k,str(out),'all',last,preds,refs)
            row['AP_7_mixed'] = (sum(last[t] for t in tasks if t not in ('DC','DB'))+row['DC_exact'])/7
            sensitivity[k] = row
        emit(out/'dc-db-exact-sensitivity.json',sensitivity)
    emit(out/'matrices.json',matrices)
    write_csv(out/'matrices.csv',[dict(policy=k,stage=s,task=t,score=v) for k,mat in matrices.items() for s,row in mat.items() for t,v in row.items()])
    write_csv(out/'summary.csv',[dict(policy=k,**m) for k,m in metrics.items()])
    source = 'VL-T5/nextqa/nextqa_data.py' if final_dcdb else 'VL-T5/src/vqa_data_memory.py'
    emit(out/'verification.json',dict(native_train_argv=p['native_train_argv'],training_gpu=p['gpu'],evaluation=hw,seed=cfg['seed'],lr=cfg['lr'],
         scope=cfg['scope'],tasks=tasks,train_epochs=cfg['epochs'],locked_validation_count=val['n'],test_count=sum(ready['selection']['test'][t]['all']['count'] for t in tasks),
         scorer=source,scorer_sha256=ready['files_sha256'][source],metric=('native WUPS includes DC/DB; exact is separate, final-only' if final_dcdb else 'native VQA annotator agreement'),
         calibration='retrospective, frozen final-validation rule',rule=val['chosen'],program_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
    emit(out/'summary.json',dict(completed=True,task=spec['task'],arm=spec['arm'],archive=spec['archive'],profile=cfg,metrics=metrics,eval_hardware=hw,training_gpu=p['gpu'],historical_top1_parity=archived_parity,training_provenance_sha256=sha(run/'provenance.json'),selection_sha256=sha(selection),matrices_sha256=sha(out/'matrices.json'),traces_sha256=traces))


def main():
    out = Path(sys.argv[1]).resolve(strict=True)
    phase = sys.argv[2]
    host()
    paths()
    from run_ours_vlt5 import configure
    import torch
    import transformers
    need(torch.__version__=='2.2.2+cu121' and transformers.__version__=='4.30.2' and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA L40S' and torch.cuda.is_bf16_supported(), 'Not the pinned single BF16 L40S runtime')
    need(os.environ['WORLD_SIZE']=='1' and os.environ['RANK']==os.environ['LOCAL_RANK']=='0', 'Require single-rank torchrun')
    hw = dict(gpu=torch.cuda.get_device_name(0),uuid=os.environ['CUDA_VISIBLE_DEVICES'],host=socket.gethostname(),torch=torch.__version__,transformers=transformers.__version__)
    spec = read(out/'spec.json')
    ready = read(pinned(out/'readiness.json',spec['readiness_sha256']))
    for name,digest in ready['files_sha256'].items():
        pinned(Path(ready['code'])/name,digest)
    configure(ready,out)
    if ready['dataset']=='nextqa':
        import nltk
        nltk.data.path[:] = [ready['nltk_data'],str(Path(ready['code'])/'VL-T5/nextqa/nltk_data')]
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a,**kw: amp(*a,**{**kw,'dtype':torch.bfloat16})
    if phase=='train' and not spec['archive']:
        train(ready,spec,out,hw)
    else:
        need(phase in ('validate','test'),'Invalid evaluation phase')
        evaluate(ready,spec,out,phase,hw)


if __name__=='__main__':
    main()
