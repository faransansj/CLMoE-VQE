"""Independent CPU collection. Recompute each metric from authenticated ordered prediction arrays."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from pair import stage, summarize
from top2_evidence import canonical_native, load, require, save, sha

N=Path('/scratch2/faransansj/ours-factorial-20261123/d'); I=Path('/scratch2/faransansj/ours-improvements-20261120/d')
PREREG='0f2fb4b262577569c5084be658570b83056b4c10021e48e847b2e60bffc0db7e'; AGG='d916fcec01110ecb92b2243423116ef4cad8048b5b634b1a1764d9439c914bd9'

def archive(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def read_stages(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def collect(root,historical,setting,output):
    require(sha(historical/'preregistration.json')==PREREG and sha(historical/'aggregate.json')==AGG,'Frozen historical evidence mismatch')
    specs=load(historical/'preregistration.json')['rows']; refs=load(historical/'aggregate.json')['rows']; rows=[]
    for spec,ref in zip(specs,refs):
        if spec['setting']!=setting: continue
        rid=spec['run_id']; cert=root/'pairs'/f'{rid}.json'; p=load(cert); src=p['source']
        require(p['complete'] and p['run_id']==rid and p['seed']==spec['seed'] and p['setting']==setting and src['native']==spec['files'] and src['native_run']==spec['run_dir'],'Cross-paired source or identity')
        ev=root/Path(src['eval_dir']).relative_to(N); warm=root/Path(src['warm_run']).relative_to(N); cold=Path(spec['run_dir']) if root==N else root/'native'/rid
        for name in ('provenance.json','stage_metrics.jsonl','config.json','reload_predictions.npz','reload.json'):
            require(sha(cold/name)==spec['files'][name],f'Changed native bytes: {name}')
        cp=load(cold/'provenance.json')['checkpoint_evidence']['checkpoints']; wc=load(ev/'warm-checkpoints.json')['checkpoints']
        require(sha(ev/'warm-checkpoints.json')==src['warm_checkpoints_sha256'] and sha(warm/'stage_metrics.jsonl')==src['warm_stage_metrics_sha256'] and sha(warm/'reload.json')==src['warm_reload_sha256'] and sha(warm/'config.json')==src['warm_config_sha256'],'Changed warm evidence')
        reload=load(warm/'reload.json'); require(reload['variant']=='native' and reload['reload_exact'] and canonical_native(archive(warm/'reload_predictions.npz'))==reload['prediction_sha256'],'No exact native warm reload')
        wt=read_stages(warm/'stage_metrics.jsonl'); ct=read_stages(cold/'stage_metrics.jsonl'); records=p['stages']
        require(len(wt)==len(ct)==len(records)==len(cp)==len(wc)==spec['tasks'] and load(warm/'stage0-tensors.json')['equal'],'Incomplete stage coverage')
        require(load(warm/'config.json')==dict(load(cold/'config.json'),run_dir=src['warm_run']),'Changed training settings')
        prev=archive(historical/'results'/rid/'predictions.npz')
        require(canonical_native(prev)==spec['native_prediction_sha256'] and sha(historical/'results'/rid/'predictions.npz')==ref['arrays_sha256'],'Historical adaptive archive mismatch')
        prior=archive(cold/'reload_predictions.npz'); require(all(np.array_equal(a,prev[k]) for k,a in prior.items()),'Cold native archived labels/routes/predictions changed')
        for k,r in enumerate(records):
            require(r['stage']==k and cp[k]['sha256']==r['cold_checkpoint_sha256'] and wc[k]['sha256']==r['warm_checkpoint_sha256'],'Missing checkpoint ID')
            require(r['train_batches']==ct[k]['resources']['training']['func']['observed_batches']==wt[k]['resources']['training']['func']['observed_batches'],'Native optimizer budget differs')
            if k:
                previous=wc[k-1]['tensor_sha256']; require(all(wc[k]['tensor_sha256'][n]==v for n,v in previous.items()),'Previously trained tensors changed')
                keys={n for n in previous if n.startswith('blocks.') and n.endswith(f'.{k-1}')}
                require(len(keys)==48 and load(warm/f'init-{k}.json')['copied_from_prior']=={n:previous[n] for n in keys},'New factors do not match prior task')
            else: require(wc[k]['tensor_sha256']==cp[k]['tensor_sha256'],'Stage zero differs from cold checkpoint')
            require(sha(warm/f'init-{k}.json')==r['init_sha256'] and sha(ev/f'router-{k}.json')==r['router_sha256'],'Changed initialization/router evidence')
            ca=historical/'results'/rid/'predictions.npz' if k==spec['tasks']-1 else ev/f'cold-{k}.npz'; wa=ev/f'warm-{k}.npz'
            require(r['cold_arrays']==str((I/'results'/rid/'predictions.npz') if k==spec['tasks']-1 else Path(src['eval_dir'])/ca.name) and r['warm_arrays']==str(Path(src['eval_dir'])/wa.name) and sha(ca)==r['cold_arrays_sha256'] and sha(wa)==r['warm_arrays_sha256'],'Array identity differs')
            a,b=archive(ca),archive(wa); bounds=ref['boundaries'][:k+2]; require(bounds==r['boundaries'],'Wrong boundaries')
            mask=prev['targets']<bounds[-1]; require(np.array_equal(prev['targets'][mask],a['targets']) and np.array_equal(prev['test_paths'][mask],a['test_paths']),'Stage examples changed')
            train=archive(warm/f'native-{k}.npz'); require(all(np.array_equal(v,b[t]) for t,v in train.items()), 'Warm native train-pass predictions mismatch')
            cells=stage(a,b,bounds,ct[k],wt[k]); require(cells==r['cells'],'Paired cells disagree with realized decisions')
        computed=summarize(spec,records,src); require(computed==p,'Metric accumulation differs')
        require(p['cells']['base']['correct']==ref['correct_native'] and p['cells']['top2']['correct']==ref['correct_top2'] and p['cells']['both']['n']==spec['n'],'Cold archive or final population differs')
        hits={name:pred==a['targets'] for name,pred in [('base',a['predictions'][:,0]),('warm',b['predictions'][:,0]),('top2',a['top2_class']),('both',b['top2_class'])]}
        transitions={x+'->'+y:{'rescued':int((~hits[x]&hits[y]).sum()),'harmed':int((hits[x]&~hits[y]).sum()),'both_correct':int((hits[x]&hits[y]).sum()),'neither_correct':int((~hits[x]&~hits[y]).sum())} for x,y in itertools.combinations(hits,2)}
        rows.append(dict(run_id=rid,seed=spec['seed'],cells=p['cells'],paired=p['paired'],final_transitions=transitions,pair_sha256=sha(cert),train_job=src['train_job'],eval_job=src['eval_job']))
    require([r['seed'] for r in rows]==list(range(1993,1998)),'Missing seeds')
    metrics=('micro_final','exact_final_micro','micro_average','task_macro_final','task_macro_average')
    cellmeans={cell:{metric:mean(r['cells'][cell][metric] for r in rows) for metric in metrics} for cell in rows[0]['cells']}
    paired={metric:{contrast:dict(mean=mean(r['paired'][metric][contrast] for r in rows),sample_sd=stdev(r['paired'][metric][contrast] for r in rows)) for contrast in changes} for metric,changes in rows[0]['paired'].items()}
    routing={cell:{key:sum(r['cells'][cell]['routing_final'][key] for r in rows) for key in ('n','second_evaluated','switched','rescued','harmed')} for cell in ('top2','both')}
    report=dict(complete=True,setting=setting,seeds=[r['seed'] for r in rows],rows=rows,five_seed_means=cellmeans,paired_changes_pp=paired,pooled_routing=routing)
    save(output,report); print(setting,cellmeans,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('setting',choices=('A20','V5')); ap.add_argument('output',type=Path); ap.add_argument('--root',type=Path,default=N); ap.add_argument('--historical',type=Path,default=I); args=ap.parse_args(); collect(args.root,args.historical,args.setting,args.output)
