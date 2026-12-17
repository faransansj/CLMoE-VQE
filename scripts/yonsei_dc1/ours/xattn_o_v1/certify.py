"""Certify received production tensors, stream controls and strict reload; no network or new model work."""
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

TASKS = 'CW TN TC DL DB DC DO CH'.split()

def load(p): return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def digest(t): return hashlib.sha256(memoryview(t.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()

def certify(root):
    oldroot = root.parent/'full-warm-lr1e3-20261126'; run = root/'runs/A-NQA-STD'; old = oldroot/'runs/A-NQA-STD'; rel = root/'runs/A-NQA-STD-reload'
    assert sha(old/'provenance.json') == '062675d1eeb48cd4aed4a9eff1405680fdfc0a2dd3a9438f3ad723ed9eec44be'
    assert sha(old/'controls.json') == '8639ad38d78c97f9d40f0ca8844c0ef6e72a1f45c56287215304b46b60a8d75c'
    assert sha(oldroot/'native-certificate.json') == 'd4fff4e549a358fd453ba474dfabe8b35a2732b95488c5a3d1c778bbccf2a050'
    ctrl, ref = load(run/'controls.json'), load(old/'controls.json')
    p, op = load(run/'provenance.json'), load(old/'provenance.json')
    s, = load(root/'summary-A-NQA-STD.json')['runs']; ready = load(root/'readiness-nextqa.json'); prep = load(root/'preparation.json')
    remote = Path((root/'remote-root.txt').read_text().strip()); jobs = dict(line.split() for line in (root/'native-jobs.tsv').read_text().splitlines()); acct = (root/'terminal-accounting.tsv').read_text().splitlines()
    for role,j in jobs.items():
        assert any(row.split('|')[:4] == [j, 'xO84-'+role,'COMPLETED','0:0'] for row in acct),role
    assert prep['job']==jobs['prepare'] and sha(root/'readiness-nextqa.json')==prep['new_sha256'] and prep['original_sha256']=='180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'
    for line in (root/'launch.sha256').read_text().splitlines():
        h,n = line.split(); assert h==sha(root/n),n
    for name,h in prep['source_changes'].items(): assert sha(root/'runtime/overlay'/name)==h
    assert p['source_files_sha256']==ready['files_sha256']=={**op['source_files_sha256'],**prep['source_changes']}
    for key in ('runtime_tools_sha256','model_files_sha256','source_patches','executable','gpu','env_freeze','python','torch','transformers','router_memory_bytes','loss_calls'):
        assert p[key]==op[key],key
    assert p['profile']==dict(op['profile'],target_profile='qv-decoder-cross-o-v1') and p['profile']==s['profile'] and p['profile']['tasks']==TASKS
    args = op['native_train_argv'].copy(); args[args.index('--output')+1]=str(remote/'runs/A-NQA-STD/snap'); assert p['native_train_argv']==[*args,'--ours_decoder_cross_o']
    assert p['ok'] and p['slurm_job_id']==ctrl['job']==jobs['train'] and s['ok'] and s['reload_exact'] and s['frozen_experts_unchanged'] and sha(run/'provenance.json')==s['provenance_sha256']
    assert p['trainable_parameters']==op['trainable_parameters']+147456 and p['stored_parameters']==op['stored_parameters']+8*147456
    assert ctrl['selection']==ref['selection']==ready['selection']['train'] and ctrl['ordered_epochs']==ref['ordered_epochs'] and len(ctrl['ordered_epochs'])==120
    assert ctrl['epochs'].keys()==ref['epochs'].keys() and ctrl['optimizer_used_lrs']==ref['optimizer_used_lrs'] and len(ctrl['optimizer_used_lrs'])==40
    totals={}; mismatch={k:[] for k in ('ordered_batches_sha256','sampled_targets_sha256')}
    for task in TASKS:
        n=steps=zeros=0
        for group in ready['groups']:
            name=task+':'+group; rates=ctrl['optimizer_used_lrs'][name]; rows=ctrl['selection'][task]['groups'][group]['count']; n+=rows; steps+=len(rates)
            length=3*(rows//80); warm=int(length*.1)
            assert len(rates)==3*math.ceil(rows/80)
            for j,pair in enumerate(rates):
                rate=.001*(j/max(1,warm) if j<warm else max(0,(length-j)/max(1,length-warm)))
                assert len(pair)==2 and all(math.isclose(x,rate,rel_tol=1e-14) for x in pair); zeros+=int(pair==[0.,0.])
            for e in range(3):
                label=f'{name}:{e}'; rec=ctrl['epochs'][label]; assert rec['rows']==rows and rec['batches']==math.ceil(rows/80)
                for k in mismatch:
                    if rec[k]!=ref['epochs'][label][k]: mismatch[k].append(label)
        totals[task]={'rows_per_epoch':n,'updates':steps,'zero_lr_updates':zeros}
    assert sum(x['rows_per_epoch'] for x in totals.values())==37231 and sum(x['updates'] for x in totals.values())==p['loss_calls']==1449
    assert sum(ready['selection']['val'][t]['all']['count'] for t in TASKS)==5289
    names={f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)}
    qv={f'{side}.block.{i}.layer.{layer}.{att}.{factor}' for i in range(12) for side,layer,att in [('encoder',0,'SelfAttention'),('decoder',0,'SelfAttention'),('decoder',1,'EncDecAttention')] for factor in 'qv'}
    target_names=sorted(qv|names); gradients=load(run/'cross_o_gradients.json'); assert gradients.keys()==ctrl['optimizer_used_lrs'].keys() and all(set(v)==names and all(math.isfinite(x) and x>0 for x in v.values()) for v in gradients.values())
    comp=load(root/'component-check.json'); assert comp['ok'] and comp['readiness_sha256']==prep['new_sha256']
    stages=[]; pref={}; visual_previous={}; allocated_mismatches=[]; initialized_mismatches=[]
    writes=p['checkpoint_writes']; assert writes==s['checkpoint_hashes'] and len(writes)==9
    for entry in writes:
        name=Path(entry['path']).name; assert sha(run/'snap'/name)==entry['sha256'] and Path(entry['path']).parent==remote/'runs/A-NQA-STD/snap'
    for name,h in p['json_artifacts_sha256'].items(): assert sha(run/'snap'/name)==h,name
    for i,t in enumerate(TASKS):
        fn=f'ours_stage_{i:02}_{t}.pth'; assert Path(writes[i]['path']).name==fn
        bankstate=torch.load(run/'snap'/fn,map_location='cpu',weights_only=False); bank=bankstate['bank']; meta=bankstate['meta']; assert meta['target_profile']=='qv-decoder-cross-o-v1' and meta['idx']==i and bank['num_experts']==i+1
        recname=f'warm_init_{i:02}.json'; receipt=load(run/'snap'/recname); oldrec=load(old/'snap'/recname); assert sha(old/'snap'/recname)==op['json_artifacts_sha256'][recname]
        assert receipt['older_frozen'] and receipt['independent_storage'] is bool(i) and receipt['source_stage']==(i-1 if i else None)
        assert set(receipt['targets'])==set(bank['projections'])==set(target_names) and set(oldrec['targets'])==qv
        changed={f:[] for f in 'AB'}; o_params=0
        for name,proj in bank['projections'].items():
            assert proj['rank']==8 and proj['alpha']==16 and set(proj['state'])=={f'{f}.{j}' for j in range(i+1) for f in 'AB'}
            for f in 'AB':
                v=proj['state'][f'{f}.{i}']; assert list(v.shape)==([8,768] if f=='A' else [768,8]) and torch.isfinite(v).all(); trace=receipt['targets'][name][f]; inherited=pref.get((name,f,i-1)); assert trace['source']==inherited and trace['initialized']==(inherited or trace['allocated'])
                if name in qv:
                    if trace['allocated']!=oldrec['targets'][name][f]['allocated']: allocated_mismatches.append([i,name,f])
                    if i==0 and trace['initialized']!=oldrec['targets'][name][f]['initialized']: initialized_mismatches.append([name,f])
                else:
                    o_params+=v.numel()
                    if digest(v)!=trace['initialized']: changed[f].append(name)
                for j in range(i): assert digest(proj['state'][f'{f}.{j}'])==pref[name,f,j]
                pref[name,f,i]=digest(v)
        assert o_params==147456 and set(changed['B'])==names and set(changed['A'])==names
        this_visual={}; native_visual=receipt['visual_initialized']
        for k,v in bank['modules'].items():
            module,idx,leaf=k.split('.',2)
            if int(idx)<i: assert digest(v)==visual_previous[k]
            else:
                assert int(idx)==i
                if i: assert native_visual[module+'.'+leaf]==visual_previous[f'{module}.{i-1}.{leaf}']
            this_visual[k]=digest(v)
        visual_previous=this_visual
        if not i: visual_init_match=native_visual==comp['stage0_visual_initials_reconstructed']
        result=p['evaluation_rows'][i]['result']; ids=result['question_ids']; expected={k:ready['selection']['test'][k]['all']['ids'] for k in TASKS[:i+1]}
        assert ids==expected==op['evaluation_rows'][i]['result']['question_ids'] and result['predictions']==load(run/f'snap/predictions_stage_{i:02}.json') and set(result['predictions'])=={qid for group in ids.values() for qid in group} and p['evaluation_rows'][i]['args']==[i]
        stages.append({'task':t,'stage':i,'inherited_factor_count':168 if i else 0,'cross_o_changed':changed,'older_projection_factors_exact':168*i,'older_visual_tensors_exact':len(this_visual)-len(native_visual)})
    matrix=load(run/'snap/results_matrix.json'); assert matrix==s['matrices']['test']['all'] and sum(map(len,matrix.values()))==36
    reload=load(rel/'reload.json'); rp=load(rel/'provenance.json'); assert reload['results']['test']==p['evaluation_rows'][-1]['result'] and reload['exact'] and reload['checkpoint_sha256']==writes[-1]['sha256'] and len(reload['results']['test']['predictions'])==9085
    assert rp['training_provenance_sha256']==sha(run/'provenance.json') and rp['result_sha256']==sha(rel/'reload.json') and rp['slurm_job_id']==jobs['reload']
    return dict(ok=True,profile='qv-decoder-cross-o-v1',jobs=jobs,baseline_job='2917275',readiness_sha256=sha(root/'readiness-nextqa.json'),provenance_sha256=sha(run/'provenance.json'),controls_sha256=sha(run/'controls.json'),strict_reload_sha256=sha(rel/'reload.json'),component_check_sha256=sha(root/'component-check.json'),target_manifest=target_names,target_manifest_sha256=hashlib.sha256(('\n'.join(target_names)+'\n').encode()).hexdigest(),per_expert_added_parameters=147456,trainable=p['trainable_parameters'],stored=p['stored_parameters'],router_memory_bytes=p['router_memory_bytes'],checked_gradient_norms=480,training=totals,full_schedule_equal=True,epoch_digest_differences=mismatch,qv_allocated_factor_differences=allocated_mismatches,stage0_shared_initial_factor_differences=initialized_mismatches,stage0_visual_initials_equal_reconstructed_reference=visual_init_match,stages=stages,test_cells=36,final_answers_reloaded_exact=9085,metrics=s['metrics']['test']['all'],acquisition={t:matrix[t][t] for t in TASKS})

if __name__=='__main__':
    root=Path(sys.argv[1]); result=certify(root); text=json.dumps(result,indent=2,allow_nan=False)+'\n'; path=root/'native-certificate.json'
    if path.exists(): assert path.read_text()==text
    else:
        with path.open('x') as f: f.write(text)
    print('XATTNO_NATIVE_CERTIFIED',result['metrics'],flush=True)
