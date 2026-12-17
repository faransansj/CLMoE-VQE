"""Read completed L40S receipts. No GPU or dataset access; no archive fallback."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from standard import ROOT, emit, need, outpath, paths, pinned, read, sha, write_csv


def bank(task,ds,seed,arm):
    paths()
    from scot_protocol import matrix_metrics
    out = outpath(task,ds,seed,arm)
    cert = read(out/'summary.json')
    p = read(pinned(out/'run/provenance.json',cert['training_provenance_sha256']))
    spec = read(out/'spec.json')
    cfg = cert['profile']
    need(cert['completed'] and cert['task']==task and cert['arm']==arm and p['ok'] and cert['eval_hardware']['gpu']=='NVIDIA L40S' and cfg==p['profile']==spec['profile'] and (cfg['seed'],cfg['dataset'],cfg['lr'])==(seed,ds,.001 if task=='task2' else .0001), 'Wrong run certificate: '+str(out))
    reuse = task=='task4c' and not (ds=='nextqa' and arm=='qv')
    need(cert['archive']==reuse and p['gpu']==cert['training_gpu'] and (reuse or p['gpu']=='NVIDIA L40S'), 'Archived, wrong-hardware or mislabelled training')
    need(cfg['scope']=='full' and not cfg['has_composition'] and not cfg['memory'] and (cfg.get('task_order')=='reverse')==(task=='task4c'), 'Wrong training profile')
    locked = read(pinned(out/'validation-selection.json',cert['selection_sha256']))
    need(locked['split']=='val' and len(locked['grid'])==85 and locked['chosen'] in locked['grid'], 'Missing retrospective policy')
    pinned(out/'val-decisions.jsonl.gz',locked['trace_sha256'])
    stages = cfg['tasks']
    need(set(cert['traces_sha256'])=={f'predictions-stage-{i:02d}.jsonl.gz' for i in range(len(stages))}, 'Missing stages')
    for key,h in cert['traces_sha256'].items():
        pinned(out/key,h)
    matrices = read(pinned(out/'matrices.json',cert['matrices_sha256']))
    need(set(matrices)=={'top1','calibrated'},'Both policies are required')
    metrics = {}
    for policy,mat in matrices.items():
        m = matrix_metrics(mat,stages)
        metrics[policy] = {f'AP_{len(stages)}':m['AP'],'Acquisition':mean(mat[t][t] for t in stages),'Forgetting':m['Forget'],'BWT':m['BWT']}
        if ds=='nextqa':
            metrics[policy]['AP_7'] = mean(mat[stages[-1]][t] for t in stages if t!='DB')
        need(metrics[policy].keys()==cert['metrics'][policy].keys() and all(abs(v-cert['metrics'][policy][k])<1e-10 for k,v in metrics[policy].items()), 'Certificate/matrix disagreement')
    return out,p,cfg,metrics,locked['chosen']


def check_pair(banks):
    qa,pa,ca,_,_ = banks['qv']
    qb,pb,cb,_,_ = banks['qv_o']
    need(cb==dict(ca,target_profile='qv-decoder-cross-o-v1') and pa['source_files_sha256']==pb['source_files_sha256'] and pa['model_files_sha256']==pb['model_files_sha256'], 'Paired source/backbone/profile mismatch')
    keys = ('host','torch','transformers','gpu')
    need(all(pa[k]==pb[k] for k in keys), 'Paired execution environment differs')
    args = []
    for p in (pa,pb):
        v = p['native_train_argv'].copy(); v[v.index('--output')+1] = '<snap>'; args.append(v)
    need(args[1]==[*args[0],'--ours_decoder_cross_o'],'More than the target flag differs')
    for path,p in [(qa,pa),(qb,pb)]:
        pinned(path/'run/controls.json',p['controls_sha256'])
    need(pa['controls_sha256']==pb['controls_sha256'],'Group/epoch ordering, minibatches, targets or optimizer rates differ; no paired row')
    for i,_ in enumerate(ca['tasks']):
        name = f'warm_init_{i:02d}.json'
        a,b = (read(d/'run/snap'/name)['targets'] for d in (qa,qb))
        need(len(a)==72 and len(b)==84 and a.keys() <= b.keys() and all(a[n][f]['allocated']==b[n][f]['allocated'] for n in a for f in ('A','B')), 'Common factor allocations differ: '+name)


def latex(caption,rows,cols):
    headings = [f'AP$_{{{c[3:]}}}$' if c.startswith('AP_') else c for c in cols]
    body = [r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',r'\begin{tabular}{l'+'r'*len(cols)+'}',r'\toprule',
            'System / decoder & '+' & '.join(headings)+r' \\ \midrule']
    for label,stats in rows:
        values = []
        for c in cols:
            m,s = stats[c]
            text = f'{m:.3f}' if s is None else f'{m:.3f} $\\pm$ {s:.3f}'
            best = (min if c=='Forgetting' else max)(v[c][0] for _,v in rows)
            values.append(r'\textbf{'+text+'}' if m==best else text)
        body.append(' & '.join([label,*values])+r' \\')
    return '\n'.join([*body,r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])


def collect(task):
    if task=='task2':
        panels = [('nextqa',[10,20,30],['qv','qv_o'])]
    elif task=='task3':
        panels = [('vqav2',[66666],['qv','qv_o'])]
    else:
        panels = [('nextqa',[10],['cold_qv','qv']),('vqav2',[66666],['cold_qv','qv'])]
    records,summary,deltas,sources,tables = [],[],[],[],[]
    for ds,seeds,arms in panels:
        cols = ['AP_8','AP_7'] if ds=='nextqa' else ['AP_10']
        cols += ['Acquisition','Forgetting','BWT']
        values = {}
        for seed in seeds:
            runs = {arm:bank(task,ds,seed,arm) for arm in arms}
            if task in ('task2','task3'):
                check_pair(runs)
            for arm,(out,p,cfg,results,rule) in runs.items():
                sources.append(dict(path=str((out/'summary.json').relative_to(ROOT)),sha256=sha(out/'summary.json'),dataset=ds,seed=seed,arm=arm,train_gpu=p['gpu'],rule=rule))
                for policy,metrics in results.items():
                    for col in cols:
                        val = metrics[col]
                        records.append(dict(dataset=ds,seed=seed,arm=arm,policy=policy,metric=col,value=val))
                        values.setdefault((arm,policy,col),[]).append(val)
        rows = []
        for arm in arms:
            label = {'qv':'Warm Q/V','qv_o':'Warm Q/V+O','cold_qv':'Cold Q/V'}[arm]
            for pol in ('top1','calibrated'):
                stats = {}
                for col in cols:
                    vals = values[arm,pol,col]
                    m,s = mean(vals),stdev(vals) if len(vals)>1 else None
                    stats[col] = m,s
                    summary.append(dict(dataset=ds,arm=arm,policy=pol,metric=col,n=len(vals),mean=m,sample_std=s))
                rows.append((label+' / '+('top-1' if pol=='top1' else 'cal.'),stats))
        if task in ('task2','task3'):
            for pol in ('top1','calibrated'):
                for col in cols:
                    diff = [b-a for a,b in zip(values['qv',pol,col],values['qv_o',pol,col])]
                    deltas.append(dict(dataset=ds,policy=pol,metric=col,seeds=seeds,plus_o_minus_qv=diff,mean=mean(diff),sample_std=stdev(diff) if len(seeds)>1 else None))
        title = ('Standard NExT-QA, matched L40S runs. Mean and sample SD over seeds 10, 20 and 30.' if task=='task2' else
                 'Standard VQAv2, matched L40S runs at seed 66666.' if task=='task3' else
                 ('Reverse NExT-QA' if ds=='nextqa' else 'Reverse VQAv2')+', L40S evaluation. Existing reverse banks retain their original training hardware.')
        tables.append(latex(title,rows,cols))
    dest = ROOT/task/'report'
    dest.mkdir(exist_ok=False)
    write_csv(dest/'per-seed.csv',records)
    write_csv(dest/'summary.csv',summary)
    emit(dest/'summary.json',dict(task=task,sources=sources,individual=records,statistics=summary,paired_differences=deltas))
    with (dest/'tables.tex').open('x') as f:
        f.write('\n'.join(tables))
    print(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['task2','task3','task4c'])
    collect(parser.parse_args().task)
