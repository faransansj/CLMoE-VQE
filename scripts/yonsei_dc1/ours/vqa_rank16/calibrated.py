"""Select the original validation-only rule, then replay the locked rule on all ten test stages."""
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import sys

from contract import NAME, READY, READY_SHA, TASKS, emit, fingerprint, get, sha


def main():
    root = Path.cwd(); out = root/'calibration'; out.mkdir()
    src, = get(root/f'summary-{NAME}.json')['runs']
    assert src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged'] and sha(READY) == READY_SHA
    refs = get(root/'references.json'); pkg = root/'calibration-code'
    original_bank = root/'rank8-bank.json'
    assert sha(original_bank) == '778712db17e16e3e2aec6e26d96c840b982f2fb7825335281d825d20d590e917'
    prior_stages = get(original_bank)['stages']
    for filename, value in refs['rank8']['calibration_code'].items():
        if filename not in ('submit.py','pin.py'):
            assert sha(pkg/filename) == value
    sys.path.insert(0,str(pkg))
    from run_bank import authenticate_readiness, build_evaluator, loader_groups, paired_batch, require_worker, selected_ids, tensor_versions
    from calibrate import DecisionEngine, Grid, RULES
    from bank_inputs import freeze_validation, validation_loaders
    from collect import metric_curve
    import torch
    require_worker(); ready = authenticate_readiness(READY)
    run = root/'runs'/NAME; provfile = run/'provenance.json'; assert sha(provfile) == src['provenance_sha256']
    prov = get(provfile); cfg = prov['profile']; bank = {'profile':cfg}
    assert cfg == dict(refs['rank8']['profile'],rank=16,alpha=32) and cfg['tasks']==TASKS and src['profile']==cfg
    argv = prov['native_train_argv'].copy(); idx = argv.index('--output')+1; assert argv[idx]==str(run/'snap')
    argv[idx] = str(out/'scratch-snap')
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a,**kw: amp(*a, **{**kw, 'dtype':torch.bfloat16})
    trainer = build_evaluator(ready,dict(prov,native_train_argv=argv),out)
    assert not trainer.model.training and not trainer.is_composition and not trainer.model.config.classifier
    gen = trainer.model.generation_config.to_dict(); assert not gen['do_sample']
    engine = DecisionEngine(gen); grid = Grid(engine); assert len(RULES)==85
    checkpoints = {x['path']:x['sha256'] for x in src['checkpoint_hashes']}
    def load(i):
        path = run/'snap'/f'ours_stage_{i:02d}_{TASKS[i]}.pth'; assert sha(path) == checkpoints[str(path)]
        meta = trainer.load_stage(path)
        assert meta['idx'] == i and meta['rank'] == 16 and meta['alpha'] == 32 and trainer.bank.num_experts==i+1
    load(9)
    freeze_validation(trainer, ready, bank, out)
    path = out/'val-decisions.jsonl.gz'
    last_val, = [r['result'] for r in prov['evaluation_rows'] if r['args']==[9] and r['kwargs']=={'split':'val'}]
    with gzip.open(path,'rt') as f:
        for task, group, loader in validation_loaders(trainer,ready,bank):
            t, g, raw = json.loads(next(f)); assert (t,g)==(task,None)==(task,group)
            assert [str(r[0]) for r in raw]==last_val['question_ids'][task]
            assert all(last_val['predictions'][str(r[0])]==r[2] for r in raw)
            assert dict(Counter(str(r[1]) for r in raw))==last_val['routing'][task]
            grid.add(t,loader,raw,[engine.checked(rec) for rec in raw])
        assert not f.read(1)
    rows, chosen = grid.finish(TASKS)
    assert rows[0]['objective'] == src['metrics']['val']['all']['AP']
    valpath = out/'validation-selection.json'
    emit(valpath,dict(chosen=chosen,grid=rows,questions=grid.n,decisions_sha256=sha(path),generation_config=gen))
    # Cross the split boundary only after committing the choice and its full grid.
    rule = tuple(get(valpath)['chosen'][k] for k in ('g','lam','tau'))
    matrix, stages = {}, []
    # The strict native checkpoint reader deliberately forbids shrinking an
    # existing bank. Rebuild for ascending historical test stages rather than
    # trying to load stage zero into the validation model's ten-expert bank.
    del trainer, loader
    import gc
    gc.collect(); torch.cuda.empty_cache()
    trainer = build_evaluator(ready,dict(prov,native_train_argv=argv),out)
    assert trainer.bank.num_experts == 0 and trainer.model.generation_config.to_dict() == gen
    for i, stage_task in enumerate(TASKS):
        load(i); versions = tensor_versions(trainer); mode = trainer.bank.mode,trainer.bank.active
        row, = [x['result'] for x in prov['evaluation_rows'] if x['args']==[i] and x['kwargs']=={'split':'test'}]
        trace = out/f'test-decisions-{i:02d}.jsonl.gz'
        with gzip.open(trace,'xt',compresslevel=1) as f:
            for task, group, loader in loader_groups(trainer,i):
                assert group is None
                raw=[]
                for batch in loader:
                    decisions = paired_batch(trainer.model,trainer.bank,trainer.router,{k:batch[k] for k in ('input_ids','vis_feats','boxes')})
                    ids=batch['question_ids']; assert len(decisions)==len(ids)
                    raw.extend([[q,*d] for q,d in zip(ids,decisions)])
                expected=list(map(str,selected_ids(ready,task,'all',None,'full')))
                assert [str(x[0]) for x in raw]==expected==row['question_ids'][task] and len(raw)==len(loader.dataset)
                f.write(json.dumps([task,group,raw],separators=(',',':'),allow_nan=False)+'\n')
        assert tensor_versions(trainer)==versions and (trainer.bank.mode,trainer.bank.active)==mode
        scores = matrix[stage_task] = {}; routes={}
        with gzip.open(trace,'rt') as f:
            for task,group,loader in loader_groups(trainer,i):
                t,g,raw=json.loads(next(f)); assert (t,g)==(task,group)
                answers, hard, selected, called, switched = {}, {}, Counter(), 0, 0
                for rec in raw:
                    q, first, answer = rec[:3]; assert q not in answers and row['predictions'][str(q)] == answer
                    expert, answers[q], used = engine.decide(engine.checked(rec),*rule)
                    hard[q]=answer; selected[expert]+=1; called+=used; switched+=expert!=first
                assert dict(Counter(str(rec[1]) for rec in raw)) == row['routing'][task]
                assert loader.evaluator.evaluate_raw(hard)['overall'] == row['scores'][task] == src['matrices']['test']['all'][stage_task][task]
                scores[task]=float(loader.evaluator.evaluate_raw(answers)['overall']); assert math.isfinite(scores[task])
                routes[task]=dict(n=len(answers),selected=dict(selected),second_evaluated=called,switched=switched)
                prior, = [p for p in prior_stages[i]['parts'] if p['task']==task and p['group'] is None]
                assert fingerprint([str(r[0]) for r in raw])==prior['ids_sha256']
                routes[task]['rank8_ordered_top1_experts_equal'] = fingerprint([r[1] for r in raw])==prior['ordered_experts_sha256'][0]
            assert not f.read(1)
        stages.append(dict(stage=i,task=stage_task,decisions_sha256=sha(trace),routing=routes,hard_answer_order_and_routing_parity=True))
    metrics,curve=metric_curve(matrix,TASKS,'all','vqav2')
    emit(out/'calibrated.json',dict(complete=True,job=os.environ['SLURM_JOB_ID'],matrix=matrix,metrics=metrics,curve=curve,stages=stages,
                                  chosen=chosen,validation_selection_sha256=sha(valpath),provenance_sha256=sha(provfile)))


if __name__=='__main__':
    main()
