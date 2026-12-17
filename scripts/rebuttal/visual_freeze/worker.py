"""C1 only: standalone torchrun worker, invoked by the admitted five-fold launcher."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from run import SEALED, checksum, dependencies, need, profile


HERE = Path(__file__).resolve().parent
CW = 'ours_stage_00_CW.pth'
VISUAL_ELEMENTS = 1_581_312
LORA_PER_TASK = 1_032_192


def control(p, out, fold):
    root = Path(os.environ['C1_CONTROL']).resolve(strict=True)
    need(root == SEALED.parent/'runs'/fold, 'Expected the matching historical L40S fold (not 1A)')
    summary_sha = checksum(root/'summary.json')
    need(summary_sha == p.read(out/'population.json')['control_summary_sha256'], 'Historical fold certificate changed')
    cert = p.read(root/'summary.json'); tr_sha = checksum(root/'training.json')
    need(cert['gate'] == 'passed' and cert['fold'] == fold and cert['campaign'] == p.METHOD and
         cert['profile'] == p.profile(p.reference(),fold) and tr_sha == cert['evidence_sha256']['training.json'],
         'Unverified historical +O training receipt')
    tr = p.read(root/'training.json'); ck_sha = checksum(root/'snap'/CW)
    need(tr['profile'] == cert['profile'] and tr['gpu'] == 'NVIDIA L40S' and ck_sha == tr['checkpoints'][CW],
         'Historical CW checkpoint or profile differs')
    return root, tr, dict(fold=fold, control_summary_sha256=summary_sha, control_training_sha256=tr_sha,
                          control_cw_checkpoint_sha256=ck_sha)


def check_profile(t, cfg):
    a = t.args
    need((t.task_list,t.composition_test_cate) == (cfg['tasks'],cfg['fold']) and t.is_composition and t.decoder_cross_o and
         (a.optim,a.lr,a.batch_size,a.valid_batch_size,a.fp16,a.epochs,a.seed,a.clip_grad_norm,a.warmup_ratio,
          a.gradient_accumulation_steps,a.memory,a.from_scratch,a.train_topk,a.valid_topk,a.freeze) ==
         ('adamw',.001,80,100,True,3,6666,5,.1,1,False,False,-1,-1,False) and
         (t.ours_args.ours_mode,t.ours_args.ours_router_memory,t.ours_args.ours_rank,t.ours_args.ours_alpha) ==
         ('expand',62,8,16), 'Wrong native C1 training or router contract')


def visual_hashes(bank):
    from warm_decoder_cross_o import tensor_digest
    return {f'{name}.{key}':tensor_digest(value) for name,slots in sorted(bank.modules.items())
            for key,value in sorted(slots[0].state_dict().items())}


def bank_row(p, t, i):
    b = t.bank
    need(b.num_experts == i+1 and len(b.projections) == 84 and b.modules and all(len(s)==1 for s in b.modules.values()),
         'Wrong expert count or duplicate physical visual slots')
    visual = list(b.modules.parameters()); active = list(b._expert_parameters(i))
    need(all(v.requires_grad == (i == 0) for v in visual) and all(v.requires_grad for v in active) and
         {id(v) for v in t.model.parameters() if v.requires_grad} == set(map(id,active)), 'Unexpected active parameters')
    nvis = sum(v.numel() for v in visual); nactive = sum(v.numel() for v in active)
    nlora = sum(v.numel() for proj in b.projections.values() for factors in (proj.A,proj.B) for v in factors)
    need(nvis == VISUAL_ELEMENTS and nlora == (i+1)*LORA_PER_TASK and nactive == LORA_PER_TASK+(nvis if i==0 else 0),
         'Measured C1 parameter budget differs from preregistration')
    return dict(stage=i, task=t.task_list[i], shared_visual_sha256=p.digest(visual_hashes(b)), visual_slots=1,
                visual_trainable=i==0, visual_elements=nvis, lora_elements=nlora, trainable_elements=nactive)


def train(p, donor, ready, cfg, out):
    import torch
    import nextqa_ours as entry
    from shared_visual import LAYOUT, same_state
    root, old, proof = control(p,out,cfg['fold'])
    rows = []; builder = entry.build_trainer

    def observe(*args, **kwargs):
        t = builder(*args, **kwargs); check_profile(t,cfg)
        save, evaluate, optimizer = t.save_stage, t.evaluate_stage, t.create_optimizer_and_scheduler
        anchor = None

        def visual_versions():
            return tuple((v.data_ptr(), v._version) for v in t.bank.modules.parameters())

        def checked_optimizer(*a, **kw):
            opt,sched = optimizer(*a, **kw)
            i = t.bank.num_experts-1
            need(i == len(rows) and type(opt).__name__ == 'AdamW', 'Wrong chronological optimizer reset')
            if i:
                # Preserve the two native decay groups, LR schedule and parameter order.
                # Exclude the frozen visual and backbone rather than relying on grad=None alone.
                for group in opt.param_groups:
                    group['params'] = [v for v in group['params'] if v.requires_grad]
                active = {id(proj.A[i]) for proj in t.bank.projections.values()} | {id(proj.B[i]) for proj in t.bank.projections.values()}
                need(active == {id(v) for g in opt.param_groups for v in g['params']} and
                     active == {id(v) for v in t.model.parameters() if v.requires_grad}, 'Optimizer owns more/less than active Q/V+O')
                def frozen(*unused):
                    need(visual_versions() == anchor and all(not v.requires_grad and v.grad is None for v in t.bank.modules.parameters()),
                         'CW visual mutated, replaced or received gradients')
                frozen(); opt.register_step_post_hook(frozen)
            return opt,sched

        def checked_eval(stage, **kw):
            result = evaluate(stage, **kw)
            if stage == 0:
                need(result == old['history'][0], 'Pre-treatment native CW ordered IDs, top-1 answers, routes or WUPS differ')
                proof.update(cw_top1_exact=True, cw_prediction_sha256=p.digest(result['predictions']))
            return result

        def checked_save(i):
            nonlocal anchor
            need(i == len(rows), 'Out-of-order C1 checkpoint')
            save(i)
            row = bank_row(p,t,i)
            if i == 0:
                ck = torch.load(out/'snap'/CW,map_location='cpu'); ref = torch.load(root/'snap'/CW,map_location='cpu')
                need(ck['bank'].pop('visual_layout') == LAYOUT and same_state(ck['bank'],ref['bank']),
                     'Pre-treatment CW visual or Q/V+O weights are not bit-identical')
                need(same_state(ck['router'],ref['router']) and ck['meta'] == ref['meta'], 'Pre-treatment CW router or examples differ')
                need(proof.get('cw_top1_exact'), 'Missing pre-treatment CW predictions')
                proof.update(cw_bank_exact=True, cw_router_exact=True)
                # The native CW optimizer has finished; never expose this slot to another update.
                t.bank.modules.requires_grad_(False)
                anchor = visual_versions()
            else:
                need(row['shared_visual_sha256'] == rows[0]['shared_visual_sha256'] and visual_versions() == anchor,
                     'Shared CW visual is not immutable through '+row['task'])
            rows.append(row)

        t.save_stage, t.evaluate_stage, t.create_optimizer_and_scheduler = checked_save,checked_eval,checked_optimizer
        return t

    entry.build_trainer = observe
    donor.METHOD = 'c1-visual-freeze'  # names the first real optimizer-step receipt, not the donor campaign
    donor.train(ready,cfg,out)
    tr = p.read(out/'training.json')
    for key in ('epochs','optimizer_lrs'):
        need(list(tr[key]) == list(old[key]) and tr[key] == old[key], 'Historical ordered training schedule differs: '+key)
    need(len(rows)==len(p.TASKS) and rows[-1]['task']=='CH', 'Incomplete visual trajectory')
    p.publish(out/'visual-freeze.json', dict(**proof, stages=rows, control_train_schedule_exact=True))


def audit_stage(p, t, tr, out, stage, prev, row):
    from warm_decoder_cross_o import tensor_digest
    name = f'warm_init_{stage:02}.json'; path = out/'snap'/name
    need(checksum(path)==tr['warm_receipts'][name] and row==bank_row(p,t,stage), 'Reloaded stage differs from C1 training')
    r = p.read(path)
    need(r['stage']==stage and r['source_stage']==(stage-1 if stage else None) and r['older_frozen'] is True and
         r['independent_storage'] is bool(stage) and r['targets'].keys()==t.bank.projections.keys(), 'Wrong warm expansion')
    if stage:
        need(r['visual_initialized']==visual_hashes(t.bank), 'CW visual differs at expansion/reload')
    current = {}
    for name,proj in t.bank.projections.items():
        for factor in 'AB':
            chain = [tensor_digest(x) for x in getattr(proj,factor)]; old = prev.get((name,factor),[])
            init = r['targets'][name][factor]
            need(chain[:-1]==old and init['source']==(old[-1] if stage else None) and
                 init['initialized']==(old[-1] if stage else init['allocated']), 'Non-warm or mutable LoRA: '+name)
            current[name,factor] = chain
    return current


class PredictionLog:
    """Observe decisions made by the sealed scorer, without selecting a second time."""
    def __init__(self, engine, stream, fold, stage):
        self.engine, self.stream, self.fold, self.stage = engine,stream,fold,stage

    def checked(self, rec):
        self.qid = rec[0]
        return self.engine.checked(rec)

    def decide(self, row, *rule):
        expert,answer,used = self.engine.decide(row,*rule)
        record = dict(fold=self.fold, stage=self.stage, task=self.task, group=self.group,
                      panel='all' if self.group is None else 'novel' if self.group==self.fold else 'seen',
                      question_id=self.qid, top1=row[1], calibrated=answer, top1_expert=row[0], calibrated_expert=expert)
        self.stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        return expert,answer,used


def test(p, donor, t, tr, ready, cfg, out, gen):
    from calibrate import DecisionEngine
    from scoring import align, freeze, loaders, score_stage
    fold = cfg['fold']; val = p.read(out/'validation-selection.json'); p.verify_selection(val)
    selection_sha = checksum(out/'validation-selection.json')
    need(val['split']=='val' and val['fold']==fold and val['generation']==gen and val['training_sha256']==checksum(out/'training.json') and
         val['decisions_sha256']==checksum(out/'val-decisions.jsonl.gz') and val['checkpoint_sha256']==tr['checkpoints']['ours_stage_07_CH.pth'],
         'Changed fold-specific calibration lock')
    winner = val['chosen']; rule = winner['g'],winner['lam'],winner['tau']
    proof = p.read(out/'visual-freeze.json'); rows = proof['stages']
    stages = []; prev = {}
    for i, task in enumerate(p.TASKS):
        ck = donor.strict_stage(t,tr,out,i); prev = audit_stage(p,t,tr,out,i,prev,rows[i])
        need(rows[i]['shared_visual_sha256']==rows[0]['shared_visual_sha256'], 'Reload lost frozen CW anchor')
        trace = out/f'decisions-{i:02}.jsonl.gz'
        stages.append(dict(stage=i, task=task, checkpoint_sha256=ck, trace=trace.name, trace_sha256=freeze(t,ready,fold,'test',i,trace)))
    p.publish(out/'frozen.json',dict(selection_sha256=selection_sha,stages=stages))
    matrices = {policy:{label:{} for label in p.LABELS} for policy in ('hard','cal')}
    for i, stage in enumerate(stages):
        pred = out/f'predictions-{i:02}.jsonl.gz'; observed = []
        with gzip.open(pred,'xt',compresslevel=1) as stream:
            log = PredictionLog(DecisionEngine(gen),stream,fold,i)
            def parts():
                for task,group,loader,recs in align(out/stage['trace'],loaders(t,fold,'test',i)):
                    log.task,log.group = task,group; calls = []
                    def score(answers):
                        result = loader.evaluator.evaluate_raw(answers); calls.append(float(result['overall'])); return result
                    yield task,group,SimpleNamespace(evaluator=SimpleNamespace(evaluate_raw=score)),recs
                    need(len(calls)==2,'Need exactly one native score for each policy and population')
                    observed.append(dict(hard=calls[0], cal=calls[1]))
            scores, coverage = score_stage(parts(),log,rule,fold,tr['history'][i])
        need(len(observed)==len(coverage),'Incomplete native scores')
        for part,values in zip(coverage,observed):
            part['native_scores'] = values
        stage.update(parts=coverage, predictions_sha256=checksum(pred))
        for policy,panels in scores.items():
            for panel,row in panels.items():
                matrices[policy][panel][stage['task']] = row
    p.cells_from(matrices)
    with (out/'matrix.csv').open('x',newline='') as stream:
        w = csv.writer(stream); w.writerow(('fold','policy','panel','training_stage','evaluated_task','native_score'))
        for policy,panels in matrices.items():
            for panel,matrix in panels.items():
                for task,row in matrix.items():
                    w.writerows((fold,policy,panel,task,key,value) for key,value in row.items())
    p.publish(out/'evaluation.json',dict(fold=fold, strict_hard_stage_parity=True, matrices=matrices, stages=stages,
              selection_sha256=selection_sha, frozen_sha256=checksum(out/'frozen.json'), visual_freeze_sha256=checksum(out/'visual-freeze.json')))


def main():
    phase,src,dest,fold = sys.argv[1:]; assets = Path(src); out = Path(dest)
    need(phase in ('train','validate','test') and assets==SEALED and out==out.resolve(strict=True) and
         out.parent.parent.name=='visual_freeze' and out.name==fold, 'Not an admitted C1 phase')
    p = dependencies(assets); cfg = profile(p,fold)
    from campaign import assigned_host
    import worker as donor
    need(Path(donor.__file__).resolve()==assets/'scripts/sclab3/xattn_o_comp/worker.py','Wrong sealed science worker')
    assigned_host(); pop = p.read(out/'population.json'); marker = p.read(out.parent/'attempt.json')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    need(pop['identity']==marker and pop['profile']==cfg and pop['readiness_sha256']==p.READINESS_SHA and
         marker['program_sha256']=={path.name:checksum(path) for path in HERE.glob('*.py')} and
         marker['assigned'][fold]==p.read(out/'launch-admission.json')['device']['uuid']==uuid, 'Worker admission or sources changed')
    import torch
    import transformers
    need(sys.executable==str(assets/'python/bin/python3.10') and os.environ['WORLD_SIZE']=='1' and os.environ['LOCAL_RANK']=='0' and
         torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA L40S' and torch.cuda.is_bf16_supported() and
         torch.__version__=='2.2.2+cu121' and transformers.__version__=='4.30.2', 'Wrong environment or GPU')
    p.pinned_environment(); ready = p.relocated(assets,out/'inputs'); donor.configure_private(ready,out)
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a,**kw: amp(*a,**{**kw,'dtype':torch.bfloat16})
    import ours_vlt5
    from shared_visual import SharedVisualBank
    ours_vlt5.ExpertBank = SharedVisualBank  # native attach/dispatch/expansion operate on C1 storage
    if phase=='train':
        train(p,donor,ready,cfg,out); return
    t,tr,gen = donor.evaluator(ready,cfg,out,phase); check_profile(t,cfg)
    if phase=='validate':
        from scoring import validate
        ck = donor.strict_stage(t,tr,out,7,final=True); result = t.evaluate_stage(7,split='test')
        need(result==tr['history'][-1], 'Fresh final reload differs in top-1 scores, routes, IDs or predictions')
        p.publish(out/'strict-reload.json',dict(exact=True,checkpoint_sha256=ck,result_sha256=p.digest(result)))
        validate(t,ready,cfg,out,gen,donor.strict_stage(t,tr,out,7))
    else:
        test(p,donor,t,tr,ready,cfg,out,gen)


if __name__=='__main__':
    main()
