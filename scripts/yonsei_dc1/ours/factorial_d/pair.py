"""Build native-micro and supplementary task-macro curves from aligned ordered predictions."""
from statistics import mean

import numpy as np
from top2_evidence import canonical_native, paired_counts, require


def group_scores(truth, pred, bounds):
    hit = truth == pred
    groups = []
    for lo, hi in zip(bounds,bounds[1:]):
        mask = (truth >= lo) & (truth < hi)
        require(bool(mask.any()), 'Empty native task group')
        groups.append({'lo':lo, 'hi_exclusive':hi, 'n':int(mask.sum()), 'correct':int(hit[mask].sum())})
    require(sum(x['n'] for x in groups) == len(truth), 'Labels outside known classes')
    pct = lambda k,n: float(np.around(100*k/n,decimals=2))
    c=int(hit.sum()); n=len(hit)
    return dict(n=n, correct=c, micro=pct(c,n), task_macro=mean(pct(g['correct'],g['n']) for g in groups), groups=groups)


def decisions(a, bounds):
    n=len(a['targets']); pred=a['predictions']; first=a['experts']; second=a['runner_up']; evaluated=a['second_evaluated']; switched=a['switched']
    require(a['test_paths'].shape == (n,) and len(set(a['test_paths'])) == n and np.array_equal(a['indices'],np.arange(n)), 'Ordered test coverage differs')
    require(pred.shape == (n,5) and all(a[k].shape==(n,) for k in ('experts','runner_up','second_evaluated','switched','first_joint','first_ridge','second_joint','second_ridge','second_class','top2_class')), 'Invalid decisions shape')
    bounds=np.asarray(bounds); K=len(bounds)-1
    require(np.all((first>=0)&(first<K)) and np.all((pred[:,0]>=bounds[first]) & (pred[:,0]<bounds[first+1])), 'Native class outside expert')
    require(evaluated.dtype==switched.dtype==bool and np.array_equal(evaluated,a['second_ridge']>a['first_joint']) and np.array_equal(switched,evaluated & (a['second_joint']>a['first_joint'])), 'Adaptive bound/ties differ')
    require(np.isfinite(a['first_joint']).all() and np.isfinite(a['first_ridge']).all() and np.isfinite(a['second_joint'][evaluated]).all() and np.isnan(a['second_joint'][~evaluated]).all(), 'Invalid decision scores')
    require(np.all(a['first_joint']<=a['first_ridge']) and np.all(a['second_joint'][evaluated]<=a['second_ridge'][evaluated]), 'Joint exceeds raw ridge bound')
    if K==1:
        require(np.all(second==-1) and not evaluated.any() and np.isneginf(a['second_ridge']).all(), 'Stage zero must not invoke any second expert')
    else:
        require(np.all((second>=0)&(second<K)&(second!=first)) and np.isfinite(a['second_ridge']).all() and np.all(a['second_ridge']<=a['first_ridge']), 'Invalid runner-up')
    runner=second[evaluated]; cls=a['second_class'][evaluated]
    require(np.all(a['second_class'][~evaluated]==-1) and np.all((cls>=bounds[runner]) & (cls<bounds[runner+1])) and np.array_equal(a['top2_class'],np.where(switched,a['second_class'],pred[:,0])), 'Wrong selected global class')
    c=paired_counts(a,bounds)
    require(c['correct_top2']-c['correct_native']==c['rescued']-c['lost'], 'Unpaired change')
    return dict(**c,harmed=c['lost'])


def stage(cold,warm,bounds,native_cold,native_warm):
    for k in ('indices','targets','test_paths','experts','runner_up','first_ridge','second_ridge'):
        require(np.array_equal(cold[k],warm[k]), f'Frozen routing/order differs: {k}')
    cells={}
    for a,row,one,two in ((cold,native_cold,'base','top2'),(warm,native_warm,'warm','both')):
        require(canonical_native(a)==row['prediction_sha256'] and len(a['indices'])==row['evaluation_count'], f'{one}: native checkpoint replay differs')
        cells[one]=group_scores(a['targets'],a['predictions'][:,0],bounds)
        cells[two]=group_scores(a['targets'],a['top2_class'],bounds)
        for group in cells[one]['groups']:
            key=f"{group['lo']:02}-{group['hi_exclusive']-1:02}"
            require(float(np.around(100*group['correct']/group['n'],2))==row['cnn_accy']['grouped'][key], 'Native task score disagrees')
        require(cells[one]['micro']==row['cnn_accy']['top1'], 'Native micro disagrees')
        cells[two]['routing']=decisions(a,bounds)
    if len(bounds)==2:
        require(len({v['correct'] for v in cells.values()})==1 and canonical_native(cold)==canonical_native(warm), 'Stage0 parity failure')
    return cells


def summarize(spec,records,source):
    require(len(records)==spec['tasks'] and [r['stage'] for r in records]==list(range(spec['tasks'])), 'Incomplete paired stages')
    cells={}
    for key in ('base','warm','top2','both'):
        rows=[r['cells'][key] for r in records]; final=rows[-1]
        micro=[r['micro'] for r in rows]; macro=[r['task_macro'] for r in rows]
        cells[key]=dict(n=final['n'],correct=final['correct'],micro_curve=micro,micro_final=micro[-1],micro_average=mean(micro),task_macro_curve=macro,task_macro_final=macro[-1],task_macro_average=mean(macro),exact_final_micro=100*final['correct']/final['n'])
        if 'routing' in final: cells[key]['routing_final']=final['routing']
    def contrasts(z):
        b,w,t,x=(cells[k][z] for k in ('base','warm','top2','both'))
        return {'warm-base':w-b,'top2-base':t-b,'both-base':x-b,'both-warm':x-w,'both-top2':x-t,'interaction':(x-w)-(t-b)}
    return dict(complete=True,run_id=spec['run_id'],setting=spec['setting'],seed=spec['seed'],cells=cells,stage0_exact=True,ordered_route_parity_all_stages=True,source=source,stages=records,paired={metric:contrasts(metric) for metric in ('exact_final_micro','micro_average','task_macro_final','task_macro_average')})
