"""Offline diagnostics on actual assets/archives, never launch a fold or update parameters."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
import sys

from protocol import (FOLDS, LABELS, REPO, TASKS, RULES, cells_from, dimensions, digest, flags, macro_mean,
                      materialize, parts, pinned_environment, population, profile, read, relocated, require, sha, verify_selection)


ARCHIVE = REPO/'artifacts/yonsei-dc1'


def archive_cells(ready):
    records = {}
    for fold in FOLDS:
        old = read(ARCHIVE/f'topk-calib-20261123/banks/A-NQA-COMP-{fold}/warm/calib.json')
        require(old['profile'] == {k:v for k,v in dict(profile(ready,fold), lr=.0001).items() if k != 'target_profile'}, 'Historical profile mismatch')
        require(len(old['val']['grid']) == len(RULES) == 85 and old['val']['n'] == dimensions(ready,fold)['val']['eligible'], 'Historical validation dimension differs')
        verify_selection(old['val'])
        cells = cells_from({p:old['cells'][p]['matrices'] for p in ('hard','cal')})
        for policy,c in cells.items():
            require(c['metrics'] == old['cells'][policy]['metrics'] and c['curves'] == old['cells'][policy]['curves'], 'Historical metrics differ')
        records[fold] = {'metrics':{p:c['metrics'] for p,c in cells.items()}}
    mean = macro_mean(records)
    require(set(mean['cal']) == set(LABELS), 'Incomplete historical mean')
    try:
        macro_mean({k:v for k,v in records.items() if k != 'G4'})
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted partial cohort')
    return mean


def check(assets, out, device):
    import torch
    from calibrate import DecisionEngine, Grid
    from scoring import score_stage
    from worker import configure_private, targets, strict_stage, audit_inheritance
    r = relocated(assets,out); cfg = profile(r,'G0')
    environment = pinned_environment()
    configure_private(r,out)
    import nextqa_ours as entry
    from nextqa_data import VQAFineTuneDataset, VQAEvaluator
    from ours_vlt5 import parse_ours_args, router_features
    from warm_decoder_cross_o import initialize_warm
    from decode import paired_batch
    o,n = parse_ours_args(flags(cfg,out/'snap'))
    sys.argv = ['nextqa_ours',*n]; args = entry.native.parse_args()
    args.gpu = device; args.rank = 0; args.world_size = 1; args.distributed = args.multiGPU = False
    t = entry.build_trainer(args,o,train=False); targets(t)
    warning = 'ARCHIVED Q/V LR1e-4 scorer check, not a new fold'
    historic = ARCHIVE/'factorial-20261123/a/attempts/full02/A-NQA-COMP-G0/warm'
    cal = read(ARCHIVE/'topk-calib-20261123/banks/A-NQA-COMP-G0/warm/calib.json')
    stage=4
    with gzip.open(ARCHIVE/'improvements-20261120/a/runs/A-NQA-COMP-G0/provenance.json.gz','rt') as stream:
        train = json.load(stream)['evaluation_rows'][stage]['result']
    task = 'DB'
    # Exercise every all/novel/seen loader of one *whole* non-anchor scored type.
    # Only this local diagnostic slices the archived trajectory; the production gate requires all 8 stages.
    expected = {k: {task:train[k][task]} for k in ('scores','scores_comp','scores_noncomp','routing','question_ids')}
    expected['predictions'] = train['predictions']
    bank = read(historic/'bank.json'); trace = historic/f'decisions-{stage:02}.jsonl.gz'
    require(sha(trace) == bank['stages'][stage]['decisions_sha256'], 'Changed archival trace')
    class NativeScorePart:
        def __init__(self, ds, split='test'):
            self.dataset=ds
            self.evaluator=VQAEvaluator(getattr(t,'dataset_dset_'+split))
    def grouped_records():
        with gzip.open(trace,'rt') as stream:
            for line in stream:
                name,g,rec = json.loads(line)
                if name != task: continue
                groups = list(range(1,81)) if g is None else r['groups'][g]
                ds = VQAFineTuneDataset('test',[],task=task,args=args,mode='test',cates=groups,verbose=False)
                ids=[str(x['video'])+'_'+str(x['qid']) for x in ds.data]
                require(ids == [row[0] for row in rec] and digest(ids) == population(r,'test',task,g)['ids_sha256'], 'Native DB coverage differs')
                yield task,g,NativeScorePart(ds),rec
    rule=cal['val']['chosen']; engine=DecisionEngine(bank['generation_config'])
    scores,proof=score_stage(grouped_records(),engine,(rule['g'],rule['lam'],rule['tau']),'G0',expected)
    for p in scores:
        for l in LABELS:
            require(scores[p][l][task] == cal['cells'][p]['matrices'][l][task][task], 'Archived calibrated native WUPS differs')
    val_trace = ARCHIVE/'topk-calib-20261123/banks/A-NQA-COMP-G0/warm/val-decisions.jsonl.gz'
    require(sha(val_trace) == cal['val']['decisions_sha256'], 'Changed validation decisions')
    seen_parts = []
    grid = Grid(engine)
    with gzip.open(val_trace,'rt') as stream:
        for line in stream:
            name,g,recs = json.loads(line)
            seen_parts.append((name,g))
            require(digest([x[0] for x in recs]) == population(r,'val',name,g)['ids_sha256'], 'Wrong archived validation population')
            if (name,g) == ('DB','G2'):
                ds = VQAFineTuneDataset('val',[],task=name,args=args,mode='val',cates=r['groups'][g],verbose=False)
                grid.add(name,NativeScorePart(ds,'val'),recs,[engine.checked(x) for x in recs])
    require(seen_parts == list(parts('G0','val')), 'Historical fold-eligible validation parts differ')
    rows,choice = grid.finish(['DB'])
    verify_selection(dict(grid=rows,chosen=choice))
    # One real CW example and a two-stage round trip; no optimizer, training loop or metric claim.
    ds=VQAFineTuneDataset('train',[],task='CW',args=args,mode='train',cates=r['groups']['G0'],verbose=False)
    batch=ds.collate_fn([ds[0]]); x={k:batch[k] for k in ('input_ids','vis_feats','boxes')}
    ck = {'checkpoints':{},'warm_receipts':{}}; prev={}
    for i,task in enumerate(TASKS[:2]):
        t.bank.add_expert(); initialize_warm(t.bank,i,out/'snap'); t.bank.set_active(i)
        t.router.observe(router_features(t.model,t.bank,batch).cpu(),i,seed=args.seed+i); t.router.fit(i+1,t.device)
        t.save_stage(i)
        fn=f'ours_stage_{i:02}_{task}.pth'; wr=f'warm_init_{i:02}.json'; ck['checkpoints'][fn]=sha(out/'snap'/fn); ck['warm_receipts'][wr]=sha(out/'snap'/wr)
        before=paired_batch(t.model,t.bank,t.router,x)
        strict_stage(t,ck,out,i); prev=audit_inheritance(t,ck,out,i,prev)
        require(before == paired_batch(t.model,t.bank,t.router,x), 'Blind candidate replay changed after strict reload')
    receipt = dict(kind='diagnostic-only', production_folds_started=0, device=device, native_model=t.model.__class__.__name__, torch=torch.__version__,
                   targets=len(t.bank.projections), diagnostic_stages_strict=2, native_db_archive=warning, native_db_parts=proof,
                   env_freeze_sha256=digest(environment), local_validation_grid={'split':'val','task':'DB','group':'G2','questions':grid.n,'rules':len(rows)},
                   archived_qv_db_hard_cal_scores=scores, fold_dimensions={f:dimensions(r,f) for f in FOLDS},
                   archival_qv_macro_only=archive_cells(r), materialized_input_files=len(read(out/'population.json')['input_sha256']))
    return receipt


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--assets',type=Path,required=True); ap.add_argument('--receipt',type=Path,required=True)
    ap.add_argument('--device',choices=('cpu','cuda:0'),required=True); a=ap.parse_args(); destination=a.receipt.resolve(); assets=a.assets.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='cross-o-comp-component-') as tmp:
        out=Path(tmp); materialize(assets,out,'G0'); report=check(assets,out,a.device)
        with destination.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print('LOCAL_COMPONENT_PASS',destination)
