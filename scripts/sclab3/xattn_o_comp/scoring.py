"""Validation-only policy lock and matched native all/novel/seen replay."""
from collections import Counter
import gzip
import json
import math

from protocol import (LABELS, RULES, TASKS, cells_from, digest, parts, population, publish, read,
                      require, sha, verify_selection)
from calibrate import DecisionEngine, Grid


def loaders(t, fold, split, stage):
    current = grouped = None
    for task, group in parts(fold,split,stage):
        if task != current:
            current, grouped = task, None
        if group is None:
            if (split,task) not in t._eval_loaders:
                t._eval_loaders[split,task] = t._loader(task,split,grouped=False)
            yield task,None,t._eval_loaders[split,task]
        else:
            if grouped is None:
                if split == 'val':  # do not retain large feature copies for unused validation tasks
                    grouped = t._loader(task,split,grouped=True)
                else:
                    if (split,task) not in t._eval_group_loaders:
                        t._eval_group_loaders[split,task] = t._loader(task,split,grouped=True)
                    grouped = t._eval_group_loaders[split,task]
            yield task,group,grouped[group]


def freeze(t, ready, fold, split, stage, path):
    from decode import paired_batch
    def state():
        return [(id(p),p._version) for p in t.model.parameters()],t.bank.mode,t.bank.active
    before = state()
    with gzip.open(path,'xt',compresslevel=1) as stream:
        for task,group,loader in loaders(t,fold,split,stage):
            records = []
            for batch in loader:
                values = paired_batch(t.model,t.bank,t.router,{k:batch[k] for k in ('input_ids','vis_feats','boxes')})
                require(len(values) == len(batch['question_ids']), 'Missing decoded question')
                records.extend([q,*v] for q,v in zip(batch['question_ids'],values))
            ids = [r[0] for r in records]
            expected = population(ready,split,task,group)
            require(len(ids) == len(set(ids)) == len(loader.dataset) == expected['count'] and digest(ids) == expected['ids_sha256'],
                    f'Wrong ordered {split} IDs: {stage}/{task}/{group}')
            stream.write(json.dumps([task,group,records],separators=(',',':'),allow_nan=False)+'\n')
    require(before == state(), 'Blind decode changed model/active expert')
    return sha(path)


def align(path, iterator):
    with gzip.open(path,'rt') as stream:
        for task,group,loader in iterator:
            t,g,records = json.loads(next(stream))
            require((t,g) == (task,group) and len(records) == len(loader.dataset), 'Trace/loader mismatch')
            yield task,group,loader,records
        require(not stream.read(1), 'Extra trace parts')


def validate(t, ready, cfg, out, gen, final_sha):
    fold = cfg['fold']
    trace = out/'val-decisions.jsonl.gz'
    trace_sha = freeze(t,ready,fold,'val',7,trace)
    engine = DecisionEngine(gen)
    grid = Grid(engine)
    counts = {}
    for task,group,loader,raw in align(trace,loaders(t,fold,'val',7)):
        grid.add(task,loader,raw,[engine.checked(r) for r in raw])
        counts[task+':'+group] = len(raw)
    require(len(RULES) == 85 and grid.n == sum(population(ready,'val',t,g)['count'] for t,g in parts(fold,'val')), 'Incomplete validation')
    rows,chosen = grid.finish(TASKS)
    publish(out/'validation-selection.json',dict(split='val',fold=fold,grid=rows,chosen=chosen,n=grid.n,counts=counts,
            generation=gen,decisions_sha256=trace_sha,checkpoint_sha256=final_sha,training_sha256=sha(out/'training.json')))


def score_stage(iteration, engine, rule, fold, history):
    scores = {p:{l:{} for l in LABELS} for p in ('hard','cal')}
    weighted = {p:{} for p in scores}
    parts_proof = []
    for task,group,loader,records in iteration:
        hard,cal = {},{}
        routes,chosen = [],[]
        for rec in records:
            q,first,answer = rec[:3]
            require(q not in hard, 'Duplicate decision')
            expert,selected,_ = engine.decide(engine.checked(rec),*rule)
            hard[q],cal[q] = answer,selected
            routes.append(first); chosen.append(expert)
        ids = list(hard)
        label = 'all' if group is None else 'novel' if group == fold else 'seen'
        if group is None:
            require(ids == history['question_ids'][task] and [history['predictions'][q] for q in ids] == list(hard.values()) and
                    dict(Counter(map(str,routes))) == history['routing'][task], 'Strict ordered rank-one replay differs: '+task)
        for policy,answers in (('hard',hard),('cal',cal)):
            value = float(loader.evaluator.evaluate_raw(answers)['overall'])
            require(math.isfinite(value), 'Nonfinite native score')
            if label == 'seen':
                total,n = weighted[policy].get(task,(0.,0))
                weighted[policy][task] = total+value*len(ids),n+len(ids)
            else:
                scores[policy][label][task] = value
        parts_proof.append(dict(task=task,group=group,n=len(ids),ids_sha256=digest(ids),hard_answers_sha256=digest(list(hard.values())),
                                cal_answers_sha256=digest(list(cal.values())),hard_routes_sha256=digest(routes),cal_routes_sha256=digest(chosen)))
    for p,by_task in weighted.items():
        scores[p]['seen'] = {t:round(s/n,2) for t,(s,n) in by_task.items()}
    for label,native_key in zip(LABELS,('scores','scores_comp','scores_noncomp')):
        require(scores['hard'][label] == history[native_key], 'Native training/reload WUPS mismatch: '+label)
    return scores,parts_proof


def test(t,tr,ready,cfg,out,gen):
    from worker import strict_stage,audit_inheritance
    fold = cfg['fold']; selection = read(out/'validation-selection.json')
    require(selection['split'] == 'val' and selection['fold'] == fold and selection['generation'] == gen and
            selection['training_sha256'] == sha(out/'training.json') and selection['decisions_sha256'] == sha(out/'val-decisions.jsonl.gz') and
            selection['checkpoint_sha256'] == tr['checkpoints']['ours_stage_07_CH.pth'], 'Changed validation calibration inputs')
    verify_selection(selection)
    winner = selection['chosen']; rule = winner['g'],winner['lam'],winner['tau']
    stages,prev = [],{}
    for i,name in enumerate(TASKS):
        ck = strict_stage(t,tr,out,i)
        prev = audit_inheritance(t,tr,out,i,prev)
        trace = out/f'decisions-{i:02}.jsonl.gz'
        stages.append(dict(task=name,stage=i,checkpoint_sha256=ck,trace=trace.name,trace_sha256=freeze(t,ready,fold,'test',i,trace)))
    publish(out/'frozen.json',dict(selection_sha256=sha(out/'validation-selection.json'),stages=stages))
    matrices = {p:{l:{} for l in LABELS} for p in ('hard','cal')}
    for i,s in enumerate(stages):
        scores,proof = score_stage(align(out/s['trace'],loaders(t,fold,'test',i)),DecisionEngine(gen),rule,fold,tr['history'][i])
        s['parts'] = proof
        for p,splits in matrices.items():
            for l,matrix in splits.items():
                matrix[TASKS[i]] = scores[p][l]
    cells_from(matrices)  # validates both exact chronological triangles before publishing
    publish(out/'evaluation.json',dict(fold=fold,strict_hard_stage_parity=True,matrices=matrices,stages=stages,
            selection_sha256=sha(out/'validation-selection.json'),frozen_sha256=sha(out/'frozen.json')))
