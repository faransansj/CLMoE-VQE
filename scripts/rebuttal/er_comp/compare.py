"""Verify all five new ER fold artifacts and compare to the released RTX3090 matrices."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from er_site import BASELINES, FOLDS, ORIGINAL, READY_SHA, SCOPE, SOURCE_SHA, TASKS, dump, historical, need, read, readiness, sha


def verify_trace(d, i, fold, ready, st):
    trace, scores = d/f'test-{i:02d}.jsonl.gz', d/f'question-scores-{i:02d}.jsonl.gz'
    need(sha(trace)==st['trace_sha256'] and sha(scores)==st['question_scores_sha256'], 'Trace digest mismatch')
    blocks = [(task,g) for task in TASKS[:i+1] for g in ((None,*FOLDS) if task!='CW' else (None,))]
    means = {}
    with gzip.open(trace,'rt') as ans, gzip.open(scores,'rt') as raw:
        for task,g in blocks:
            t,g1,aa = json.loads(next(ans)); u,g2,ss = json.loads(next(raw))
            row = ready['selection']['test'][task]
            ids = (row['all'] if g is None else row['groups'][g])['ids']
            need((t,g1)==(u,g2)==(task,g) and [q for q,_ in aa]==[q for q,_ in ss]==ids, 'Wrong population')
            need(all(isinstance(a,str) for _,a in aa) and all(math.isfinite(v) and 0<=v<=1 for _,v in ss), 'Bad raw prediction/score')
            # Use native left-to-right accumulation, including on CPython >=3.12.
            total = 0.
            for _,v in ss:
                total += v
            means[task,g] = (100*(total/len(ids)),len(ids))
        need(not ans.read() and not raw.read(), 'Unexpected extra test blocks')
    for t in TASKS[:i+1]:
        need(means[t,None][0] == st['cells']['all'][t], 'All score mismatch')
        if t!='CW':
            seen = [means[t,g] for g in FOLDS if g!=fold]
            total = 0.
            for v,n in seen:
                total += v*n
            need(means[t,fold][0] == st['cells']['novel'][t] and round(total/sum(n for _,n in seen),2)==st['cells']['seen'][t], 'Novel/Seen score mismatch')
    if i == 7:
        for path in (trace,scores):
            with gzip.open(path,'rb') as a, gzip.open(d/'reload'/path.name,'rb') as b:
                for line in a:
                    need(line == b.readline(), 'Final reload trace mismatch')
                need(not b.read(), 'Final reload trailing records')


def fold_evidence(d, fold, ready, cell_rows, *, check_weights):
    olddir,old,orig = historical(fold)
    cur,setup,inp,adm = [read(d/f) for f in ('complete.json','setup.json','inputs.json','admission.json')]
    need(read(d/'exit.json')['returncode']==0 and cur['complete'] and cur['strict_reload'] and cur['job'] is None and
         cur['method']=='ER' and cur['dataset']=='nextqa' and cur['fold']==fold and cur['seed']==6666 and cur['tasks']==TASKS and
         cur['profile']==old['profile']==setup['profile'] and cur['run_id']==d.parent.name==adm['attempt'] and adm['fold']==fold, 'Wrong experiment')
    need(sha(d/'setup.json')==cur['setup_sha256'] and sha(d/'inputs.json')==setup['inputs_sha256'] and sha(d/'admission.json')==setup['admission_sha256'] and
         sha(d/'er_native.py')==adm['trainer_sha256']==setup['implementation_sha256'], 'Wrong setup/admission')
    expected = orig['argv'].copy(); expected[expected.index('--output')+1] = setup['argv'][setup['argv'].index('--output')+1]
    need(setup['argv']==expected and orig['gpu']=='NVIDIA GeForce RTX 3090' and setup['gpu']==inp['device']=='NVIDIA L40S' and
         inp['uuid']==adm['gpu_uuid']==setup['uuid'] and inp['host'].split('.')[0]=='user-G5500-V7' and inp['env_matches_original'] and
         setup['source_sha256']==SOURCE_SHA and setup['readiness_sha256']==READY_SHA and setup['generation']==orig['generation'] and
         setup['trainable_parameters']==orig['trainable_parameters'] and setup['initialization']==orig['initialization'], 'Hardware or paper defaults differ')
    same_replay, stream, updates = True, True, True
    need(set(cur['matrices'])=={'novel','seen','all'} and all(list(m)==TASKS for m in cur['matrices'].values()), 'Wrong stage matrices')
    for i,t in enumerate(TASKS):
        name = f'stage-{i:02d}.json'
        need(sha(d/name)==cur['stage_sha256'][name] and sha(olddir/name)==old['stage_sha256'][name], 'Stage fingerprint mismatch')
        s,h = read(d/name),read(olddir/name)
        ck = d/f'stage-{i:02d}.pth'
        need(s['task']==t and s['checkpoint']==ck.name, 'Checkpoint identity mismatch')
        if check_weights:
            need(ck.stat().st_size==s['checkpoint_bytes'] and sha(ck)==s['checkpoint_sha256'], 'Checkpoint mismatch')
        if i:
            need(0<s['replay']['count']<=500 and sha(d/f'replay-{i:02d}.json')==s['replay']['sha256'], 'Bad replay')
        else:
            need(s['replay']['count']==0, 'CW cannot replay')
        same_replay &= s['replay']==h['replay']
        need(len(s['epochs'])==len(h['epochs'])==(12 if i else 15) and all(e['updates']>0 for e in s['epochs']), 'Incomplete passes')
        keys = ('group','epoch','current','replay','steps')
        stream &= all(all(e[k]==v[k] for k in keys) for e,v in zip(s['epochs'],h['epochs']))
        updates &= all(e['updates']==v['updates'] for e,v in zip(s['epochs'],h['epochs']))
        for split,m in cur['matrices'].items():
            row = m[t]; need(row==s['cells'][split] and list(row)==TASKS[0 if split=='all' else 1:i+1], 'Wrong matrix row')
            for task,score in row.items():
                prior = old['matrices'][split][t][task]
                cell_rows.append(dict(fold=fold,subset=split,stage=t,task=task,L40S=score,RTX3090=prior,delta_pp=score-prior,exact=score==prior))
        verify_trace(d,i,fold,ready,s)
    metrics = {}
    for split,m in cur['matrices'].items():
        cols = TASKS if split=='all' else TASKS[1:]
        final = m['CH']; retained = cols[:-1]
        met = dict(AP=mean(final[k] for k in cols), BWT=mean(final[k]-m[k][k] for k in retained),
                   Forget=mean(max(m[s][k] for s in TASKS[TASKS.index(k):-1])-final[k] for k in retained))
        need(all(math.isclose(v,cur['metrics'][split][k],rel_tol=0,abs_tol=1e-12) for k,v in met.items()), 'Bad native metric')
        metrics[split] = met
    return cur, old, dict(complete_sha256=sha(d/'complete.json'), original_sha256=ORIGINAL[fold], gpu_uuid=inp['uuid'],
                          parent_1A=adm['parent_1A'], same_recorded_replay=same_replay, same_epoch_stream_counts=stream,
                          same_completed_update_counts=updates, metrics=metrics)


def save_csv(path, rows, verify):
    if verify:
        with path.open(newline='') as f:
            need(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows], 'Changed CSV: '+str(path))
        return
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def panels(doc):
    return {p:[mean(r.values()),mean(v for k,v in r.items() if k!='DB')] for p in ('novel','seen') for r in [doc['matrices'][p]['CH']]}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('attempt',type=Path)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--verify',action='store_true',help='Read-only verification, including all checkpoint bytes')
    checks.add_argument('--verify-compact',action='store_true',help='Read-only local verification; weights retained and verified on server, not rehashed here')
    a = p.parse_args(); verify = a.verify or a.verify_compact
    folder = a.attempt.resolve(strict=True); need(folder.parent.name==SCOPE and folder.parents[1].name=='rebuttal_experiments', 'Invalid attempt path')
    outputs = ['comparison.json','comparison.csv','stage_comparison.csv']
    need(verify or all(not (folder/n).exists() for n in outputs), 'Already exported; keep prior products')
    need(sha(BASELINES)=='104b95047167a598814eb0aad7c7737efd8447f63d962dbe4b25555e69330a86', 'Changed historical comparator')
    historical_panels = read(BASELINES)['per_fold_AP']; ready = readiness()
    table = {s:historical_panels[s] for s in ('ours_cal','ours_hard','scot_public')}
    table.update(ER_L40S={},ER_RTX3090={}); cells,rows,verification = [],[],{}
    for fold in FOLDS:
        cur,old,v = fold_evidence(folder/fold,fold,ready,cells,check_weights=not a.verify_compact); verification[fold] = v
        for key,doc in [('ER_L40S',cur),('ER_RTX3090',old)]:
            table[key][fold] = panels(doc)
        for subset in ('novel','seen'):
            new,prior = table['ER_L40S'][fold][subset],table['ER_RTX3090'][fold][subset]
            need(all(abs(a-b)<1e-10 for a,b in zip(prior,historical_panels['ER'][fold][subset])), 'Historical fold AP mismatch')
            for label,n,b in [*zip(('AP7','AP6'),new,prior),('BWT',cur['metrics'][subset]['BWT'],old['metrics'][subset]['BWT'])]:
                rows.append(dict(fold=fold,subset=subset,metric=label,L40S=n,RTX3090=b,delta_pp=n-b,exact=n==b))
    need(len({v['parent_1A']['sha256'] for v in verification.values()})==1, 'Mixed prerequisite attempts')
    macro = {s:{p:[mean(byfold[f][p][j] for f in FOLDS) for j in (0,1)] for p in ('novel','seen')} for s,byfold in table.items()}
    for subset in ('novel','seen'):
        for metric in ('AP7','AP6','BWT'):
            foldrows = [r for r in rows if r['fold'] in FOLDS and r['subset']==subset and r['metric']==metric]
            n,b = [mean(r[k] for r in foldrows) for k in ('L40S','RTX3090')]
            rows.append(dict(fold='five-fold mean',subset=subset,metric=metric,L40S=n,RTX3090=b,delta_pp=n-b,exact=n==b))
    save_csv(folder/outputs[1],rows,verify); save_csv(folder/outputs[2],cells,verify)
    result = dict(status='verified',scope=SCOPE,seed=6666,lr=1e-4,per_fold_AP=table,macro_AP=macro,
         score_definition='[AP7, AP6 excluding DB evaluation only]; native WUPS (%), native Seen rounding, macro across folds',
         comparison=rows, verification=verification, all_matrix_cells_exact=all(r['exact'] for r in cells),
         max_abs_matrix_difference_pp=max(abs(r['delta_pp']) for r in cells), original_raw_predictions_compared=False,
         original_raw_note='Archived original fold stage hashes/score matrices; no local original ER composition raw traces. No prediction-level identity claim.',
         source_sha256={'counterpart_panels':sha(BASELINES),**{n:sha(folder/n) for n in outputs[1:]}})
    if verify:
        need(read(folder/outputs[0])==result, 'Comparison JSON changed')
        print('Verified predictions, scores and receipts;', 'weights not rehashed locally' if a.verify_compact else 'all checkpoint bytes verified')
    else:
        dump(folder/outputs[0], result)
    print(folder/'comparison.json')


if __name__ == '__main__':
    main()
