"""Rebuild Tables 1–3 and their auditable Protocol A data from the repository root.

python3 -B experiments/paper_results/generate_tables.py
Run scot_evidence.py and any newly completed baseline importer first. Requires only stdlib.
"""
import csv
from collections import Counter, defaultdict
from statistics import mean, stdev

from table_records import (DATASETS, FOLDS, HERE, REPO, RESULTS, SINGLE, TABLES, collect,
                           load, ours, rel, require, write_csv, write_records)

PUBLISHED_MAIN = ('Joint', 'Vanilla', 'EWC', 'MAS', 'ER', 'DER', 'VS', 'VQACL', 'QUAD', 'SCoT')
PUBLISHED_GROUPS = ('DER', 'VS', 'ER', 'VQACL', 'QUAD', 'SCoT')
WARM, FULL = ours('warm', 'hard'), ours('warm', 'cal')
CONTROLLED = ('Vanilla', 'ER', 'SCoT (public)', 'SCoT (paper)', WARM, FULL)
ABLATION = (SINGLE, ours('cold', 'hard'), ours('cold', 'cal'), WARM, FULL, ours('warm', 'sum'))
GROUPS = tuple(f'Group_{i}' for i in range(1, 6))
SCORED_POP = {'vqav2':'six-type supplement', 'nextqa':'native'}
M1 = ('AP', 'Forget')
M2 = ('Seen_AP', 'Novel_AP', 'Gap', 'Novel_Forget')
DS_LABEL = {'vqav2':'VQAv2', 'nextqa':'NExT-QA'}
PUBLISHED = HERE/'sources/published_results.csv'
CAMPAIGN = HERE/'configs/campaign_status.json'
ADMISSION = HERE/'configs/baseline_admission.json'
FOLD_DATA = RESULTS/'table2_folds.csv'
SHARED = ['method','variant','measurement_source','implementation','evidence','panel','population','note']
META = ['protocol_id','status','n_types','n_seeds','seeds','completed_folds','expected_folds',
        'certified_folds','coverage','matrix_ids','source','raw_source','jobs']


def origin(method):
    return method if method in ('SCoT', 'QUAD') else 'VQACL'


def short_method(method):
    return {SINGLE:'Single LoRA', ours('cold','hard'):'Cold top-1', ours('cold','cal'):'Cold cal. top-2',
            WARM:'Warm top-1', FULL:'Warm cal. top-2', ours('warm','sum'):'Warm raw-sum top-2'}.get(method,method)


def summary(points, keys):
    # One sample per independent seed; a composition sample is already a paired five-fold mean.
    seeds = sorted(points)
    s = dict(n_seeds=len(seeds), seeds=';'.join(map(str, seeds)) or None)
    for k in keys:
        vals = [points[i][k] for i in seeds]
        s[k] = mean(vals) if vals else None
        s[k+'_std'] = stdev(vals) if len(vals) > 1 else None
    return s


def joined(values):
    return ';'.join(dict.fromkeys(str(v) for v in values if v is not None and v != '')) or None


def matrix_link(r):
    if 'raw_certificate' in r.proof:
        return r.proof['source']+'#/matrices/'+r.subset
    if 'source' in r.proof:
        return r.proof['source']
    return rel(r.source)+'#'+r.pointer


def local_protocol(ds, population):
    return {'standard':'A-local-standard', 'native':'A-local-composition-native',
            'six-type supplement':'A-local-composition-vqa6'}[population]


def local_row(method, ds, population, items, jobs):
    native = method.startswith('Ours (') or method == SINGLE
    submitted = bool(jobs)
    implementation = 'official' if native else ('adapted' if items or submitted else 'unknown')
    return dict(dataset=ds, method=method, variant=method, measurement_source='local',
                implementation=implementation, evidence='certified archive' if items else 'campaign/admission',
                panel='Local pretrained BF16', population=population, protocol_id=local_protocol(ds,population),
                source=rel(RESULTS/'table_matrix_sources.json') if items else rel(CAMPAIGN if jobs else ADMISSION),
                matrix_ids=joined(r.ident for r in items), raw_source=joined(matrix_link(r) for r in items),
                jobs=joined(str(j['job'])+':'+j['state'] for j in jobs))


def job_status(job):
    state = job['state'].split()[0].rstrip('+')
    if state in ('PENDING','CONFIGURING','REQUEUED','SUSPENDED'):
        return 'submitted'
    if state in ('RUNNING','COMPLETING'):
        return 'running'
    if state == 'COMPLETED':
        return 'certified; awaiting export' if job.get('raw_certified') else 'completed; awaiting certification'
    if state in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'):
        return 'failed'
    return 'submitted; state unknown'


def availability(jobs):
    counts = Counter(map(job_status,jobs))
    if len(counts) == 1:
        return next(iter(counts))
    return ', '.join(f'{n} {s}' for s,n in sorted(counts.items())) or 'not measured'


def measured_main(records, campaign):
    rows = []
    for method in CONTROLLED:
        for ds in DATASETS:
            items = [r for r in records if (r.method,r.dataset,r.fold,r.subset)==(method,ds,None,'all')]
            jobs = [j for j in campaign if (j['method'],j['dataset'],j['fold'])==(method,ds,None)]
            row = local_row(method,ds,'standard',items,jobs)
            row.update(summary({r.seed:r.metrics for r in items},M1),
                       status='measured' if items else availability(jobs), n_types=10 if ds=='vqav2' else 8,
                       note='Separate update/memory budgets; calibration uses final validation, earlier stages replayed retrospectively.')
            rows.append(row)
    return rows


def measured_gen(records, campaign):
    rows, folds = [], []
    for ds in DATASETS:
        for population in (('native','six-type supplement') if ds=='vqav2' else ('native',)):
            size = 6 if population.startswith('six') else (9 if ds=='vqav2' else 7)
            prefix = 'supplementary_6type_' if size==6 else ''
            for method in (*CONTROLLED, SINGLE):
                items = [r for r in records if (r.method,r.dataset)==(method,ds) and r.fold and r.subset in ('seen','novel')]
                jobs = [j for j in campaign if (j['method'],j['dataset'])==(method,ds) and j['fold']]
                by_seed = defaultdict(dict)
                for r in items:
                    by_seed[r.seed][r.fold,r.subset] = r
                row = local_row(method,ds,population,items,jobs)
                points, coverage = {}, {}
                for seed,bank in sorted(by_seed.items()):
                    complete = {}
                    for fold in FOLDS[ds]:
                        if (fold,'seen') not in bank or (fold,'novel') not in bank:
                            continue
                        seen, novel = (bank[fold,s] for s in ('seen','novel'))
                        # Collectors bind both subset exports to the same training/checkpoint receipt.
                        require(seen.proof.get('checkpoints',seen.proof.get('job')) ==
                                novel.proof.get('checkpoints',novel.proof.get('job')), f'{method}/{fold}: unpaired')
                        se, nv = (r.metrics[prefix+'AP'] for r in (seen,novel))
                        scores = dict(Seen_AP=se,Novel_AP=nv,Gap=se-nv,Novel_Forget=novel.metrics[prefix+'Forget'])
                        complete[fold] = scores
                        folds.append(dict(**row,seed=seed,fold=fold,**scores) | dict(
                            source=rel(RESULTS/'table_matrix_sources.json'),raw_source=joined(matrix_link(r) for r in (seen,novel)),
                            matrix_ids=seen.ident+';'+novel.ident))
                    coverage[seed] = len(complete)
                    if len(complete)==len(FOLDS[ds]):
                        points[seed] = {k:mean(x[k] for x in complete.values()) for k in M2}
                n = max(coverage.values(),default=0)
                done = max(n,len({j['fold'] for j in jobs if j['state']=='COMPLETED'}))
                row.update(summary(points,M2), n_types=size, completed_folds=done, certified_folds=n,
                           expected_folds=len(FOLDS[ds]), coverage=joined(f'{s}:{c}/5' for s,c in coverage.items()),
                           status='measured' if points else availability([j for j in jobs if not any(
                               (j['fold'],'seen') in bank and (j['fold'],'novel') in bank for bank in by_seed.values())]),
                           note='Only complete paired five-fold seeds enter averages. Completed includes jobs awaiting raw certification; certified counts are paired subset matrices per seed.')
                rows.append(row)
    return rows, folds


def published():
    # Source row numbers point to the audited transcription, not to a secondary local result.
    with PUBLISHED.open(newline='') as f:
        cells = [dict(r, source=f'{rel(PUBLISHED)}#L{i}') for i,r in enumerate(csv.DictReader(f),2)]
    groups = defaultdict(list)
    for r in cells:
        if r['dataset'] not in DS_LABEL.values() or r['method'] not in PUBLISHED_MAIN or r['variant'] != 'VL-T5':
            continue
        if r['quantity'] in ('prose','printed_delta') or r['metric'] not in ('AP','AF','Forget'):
            continue
        if r['subset'] not in ('standard','novel','seen'):
            continue
        if r['table'] not in ('Table 1','Table 2'):
            continue
        groups[r['dataset'],r['paper'],r['table'],r['method'],r['variant'],r['protocol_id'],
               'standard' if r['subset']=='standard' else 'composition'].append(r)
    main, gen, folds = [], [], []
    for (dataset,paper,table,method,variant,protocol,kind), rr in groups.items():
        ds = next(k for k,v in DS_LABEL.items() if v==dataset)
        row = dict(dataset=ds,method=method,variant=variant,protocol_id=protocol,measurement_source=rr[0]['measurement_source'],
                   implementation=rr[0]['implementation'],evidence=paper+' '+table,population=kind,
                   panel='Published', 
                   note=joined(r['notes'] for r in rr),status='published',source=joined(r['source'] for r in rr),
                   raw_source=joined(r['pdf_url']+'#page='+r['page'] for r in rr), n_types=joined(r['denominator'] for r in rr))
        row['seen_denominator'] = joined(r['denominator'] for r in rr if r['subset']=='seen')
        row['novel_denominator'] = joined(r['denominator'] for r in rr if r['subset']=='novel')
        def values(part):
            v = {}
            for r in part:
                if kind=='standard':
                    key = 'Forget' if r['metric']=='AF' else r['metric']
                else:
                    key = r['subset'].title()+'_'+('Forget' if r['metric']=='AF' else r['metric'])
                require(key not in v, f'Duplicate published cell: {paper}/{table}/{method}/{variant}/{dataset}/{key}')
                v[key] = None if r['value'] in ('','-','—') else r['value']
            if v.get('Seen_AP') is not None and v.get('Novel_AP') is not None:
                v['Gap'] = round(float(v['Seen_AP'])-float(v['Novel_AP']),2)
            return v
        if kind=='standard':
            main.append(dict(**row,**values(rr)))
            continue
        by_fold = defaultdict(list)
        for r in rr:
            by_fold[r['fold']].append(r)
        printed = {f:part for f,part in by_fold.items() if f.startswith('G')}
        for f,part in printed.items():
            folds.append(row | values(part) | dict(fold=f,source=joined(r['source'] for r in part)))
        if avg := by_fold.get('Avg') or by_fold.get(''):
            paired = sum({'seen','novel'} <= {r['subset'] for r in part} for part in printed.values())
            gen.append(row | values(avg) | dict(completed_folds=paired if printed else None,
                       expected_folds=5 if printed else None,coverage=f'{paired}/5' if printed else 'not reported'))
    return main,gen,folds


def ablations(records, gen):
    rows, extra = [], []
    for ds in DATASETS:
        for foldset, subset, denom in [(None,'all','native'), *[(FOLDS[ds], s, d) for s in ('all','seen','novel') for d in
                            (('native','six') if ds=='vqav2' and s!='all' else ('native',))]]:
            wanted = (None,) if foldset is None else foldset
            def cell(init, variant):
                method = SINGLE if init=='single' else ours(init,variant)
                rr = [r for r in records if r.dataset==ds and r.method==method and r.subset==subset and r.fold in wanted
                      and not r.source.is_relative_to(RESULTS/'baselines')]
                require(len(rr) == len(wanted) and {r.fold for r in rr} == set(wanted) and len({r.seed for r in rr})==1, method)
                prefix = 'supplementary_6type_' if denom=='six' else ''
                m = {k:mean(r.metrics[prefix+k] for r in rr) for k in ('AP','Forget','acquisition')}
                # All six supplementary tasks are old at the true final stage.
                m['old_task_final'] = m['AP'] if denom=='six' else mean(r.metrics['old_task_final'] for r in rr)
                return m, rr
            combo = [(i,v) for i in ('cold','warm') for v in ('hard','sum','mean','cal')]
            if foldset is None:
                combo.insert(0,('single','hard'))
            cells = {key:cell(*key) for key in combo}
            full = cells['warm','cal'][0]
            out = rows if foldset is None else extra
            seed = cells['cold','hard'][1][0].seed
            common = dict(dataset=ds, subset=subset, n_types=(6 if denom=='six' else cells['cold','hard'][1][0].metrics['n_tasks']),
                          n_folds=(len(wanted) if foldset else None), n_seeds=1, seeds=seed, AP_std=None, Forget_std=None)
            population = 'standard' if foldset is None else ('six-type supplement' if denom=='six' else 'native')
            common.update(measurement_source='local',implementation='official',protocol_id=local_protocol(ds,population),
                          source=rel(RESULTS/'table_matrix_sources.json'))
            for (init, variant), (metrics, rr) in cells.items():
                ref = 'single' if init=='single' else ('copy previous Q/V' if init=='warm' else 'fresh Q/V')
                decision = 'one expert' if init=='single' else rr[0].method.split(', ',1)[1][:-1]
                row = dict(**common, row_kind='cell', expert_init=ref, selector=decision, contrast=None,
                           method=rr[0].method,matrix_ids=joined(r.ident for r in rr),
                           raw_source=joined(matrix_link(r) for r in rr), **metrics)
                for k in ('trainable_parameters','stored_adapter_parameters'):
                    budgets = {r.proof[k] for r in rr}
                    require(len(budgets)==1,f'{ds}/{ref}: parameter budget differs across folds')
                    row[k], = budgets
                row['budget_source'] = joined(r.proof['budget_source'] for r in rr)
                for k in M1:
                    row['full_minus_cell_'+k] = None if metrics[k] is None else full[k]-metrics[k]
                out.append(row)
            for variant, label in [('sum','fixed sum'),('cal','validation-calibrated')]:
                contrasts = {'copy at top-1': [(1,'warm','hard'),(-1,'cold','hard')],
                             'top-2 at fresh init':[(1,'cold',variant),(-1,'cold','hard')],
                             'copy at top-2':[(1,'warm',variant),(-1,'cold',variant)],
                             'top-2 at copied init':[(1,'warm',variant),(-1,'warm','hard')],
                             'interaction':[(1,'warm',variant),(-1,'warm','hard'),(-1,'cold',variant),(1,'cold','hard')]}
                for contrast, terms in contrasts.items():
                    met = {k:None if full[k] is None else sum(s*cells[i,v][0][k] for s,i,v in terms) for k in M1}
                    source = [r for _,i,v in terms for r in cells[i,v][1]]
                    out.append(dict(**common,row_kind='contrast',expert_init=None,selector=label,contrast=contrast,
                                    matrix_ids=joined(r.ident for r in source),raw_source=joined(matrix_link(r) for r in source),**met))
    fields = ['dataset','subset','n_types','n_folds','n_seeds','seeds','row_kind','expert_init','selector','contrast',
              'method','measurement_source','implementation','protocol_id','source','raw_source','AP','Forget',
              'acquisition','old_task_final','trainable_parameters','stored_adapter_parameters','budget_source',
              'full_minus_cell_AP','full_minus_cell_Forget','AP_std','Forget_std','matrix_ids']
    write_csv(RESULTS/'ablation_standard.csv', fields, rows)
    write_csv(RESULTS/'ablation_composition.csv', fields, extra)
    novel = {(r['dataset'],r['method']):r for r in extra if r['row_kind']=='cell' and r['subset']=='novel'
             and r['protocol_id']==local_protocol(r['dataset'],SCORED_POP[r['dataset']])}
    display = []
    for row in rows:
        method, ds = row.get('method'), row['dataset']
        if row['row_kind']!='cell' or method not in ABLATION:
            continue
        if method == SINGLE:
            comp, = (r for r in gen if (r['dataset'],r['method'],r['population'])==(ds,SINGLE,SCORED_POP[ds]))
            score, n = comp['Novel_AP'], comp['certified_folds']
        else:
            comp = novel[ds,method]
            score, n = comp['AP'], comp['n_folds']
            require(n==5, f'{method}/{ds}: incomplete novel ablation')
        display.append(dict(row, expansion=method!=SINGLE, qv_warm=method in (WARM,FULL,ours('warm','sum')),
                            calibrated_top2=method in (FULL,ours('cold','cal')), Novel_AP=score,
                            novel_certified_folds=n, novel_population=SCORED_POP[ds],
                            novel_source=comp['source'],novel_raw_source=comp['raw_source'],
                            novel_matrix_ids=comp['matrix_ids']))
    display.sort(key=lambda r:(DATASETS.index(r['dataset']),ABLATION.index(r['method'])))
    write_csv(TABLES/'table3_ablation.csv', [*fields,'expansion','qv_warm','calibrated_top2','Novel_AP',
              'novel_certified_folds','novel_population','novel_source','novel_raw_source','novel_matrix_ids'], display)
    return display


def tex_table(name, caption, label, spec, header, body):
    data = '\n'.join([r'% Requires booktabs,longtable (and amssymb for the ablation).',
                      r'\begingroup\footnotesize\setlength{\tabcolsep}{2pt}',r'\begin{longtable}{'+spec+'}',
                      r'\caption{'+caption+r'}\label{tab:'+label+r'} \\',r'\toprule',
                      *header,r'\midrule\endfirsthead',r'\toprule',*header,r'\midrule\endhead',
                      *body,r'\bottomrule',r'\end{longtable}',r'\endgroup',''])
    (TABLES/(name+'.tex')).write_text(data)


def val(x, std=None):
    if x is None:
        return '---'
    if isinstance(x, str):  # Preserve source-paper precision.
        return x
    return f'{x:.3f}'+(f' $\\pm$ {std:.3f}' if std is not None else '')


def line(fields):
    return ' & '.join(fields)+r' \\'


def span(n, text):
    return r'\multicolumn{'+str(n)+r'}{l}{\emph{'+text+r'}} \\'


def tex(s):
    return str(s).translate(str.maketrans({'_':r'\_', '&':r'\&', '%':r'\%', '#':r'\#',
                                          '↑':r'$\uparrow$', '↓':r'$\downarrow$'}))




def short_status(status):
    names = {'submitted':'SUB','running':'RUN','failed':'FAIL','not measured':'NM',
             'completed; awaiting certification':'CERT?','certified; awaiting export':'EXP?',
             'submitted; state unknown':'UNK','not reported':'NR'}
    if status in names:
        return names[status]
    for key in sorted(names,key=len,reverse=True):
        status = status.replace(key,names[key])
    return status


STATUS_KEY = ('NR: not reported; NM: not locally measured; SUB/RUN: submitted/running; FAIL: failed; '
              'CERT?/EXP?: awaiting raw certification/local export; UNK: submitted, state unknown. ')


def primary(rows, table):
    """Index local rows and original (not reprinted) VL-T5 results separately."""
    index = {}
    for r in rows:
        if r['measurement_source']=='published' and r['evidence']!=f"{origin(r['method'])} Table {table}":
            continue
        key = r['measurement_source'],r['dataset'],r['method']
        require(key not in index, f'Duplicate table {table} row: {key}')
        index[key] = r
    return index


def memory(method, ds):
    if method == 'Joint':
        return '---', '---', 'inapplicable'
    if method in ('Vanilla','EWC','MAS'):
        return 'None', 'None', 'none'
    if method in (WARM,FULL):
        return (500 if ds=='vqav2' else 62), 'router feat.', 'features per task'
    return (5000 if ds=='vqav2' else 500), ('Q' if method=='QUAD' else 'Q+I'), 'replay examples total'


def table_one(standard, composition):
    std = primary(standard,1)
    gen = primary([r for r in composition if r['measurement_source']=='published'
                   or r['population']==SCORED_POP[r['dataset']]],1)
    metrics = (*M1,'Novel_AP','Novel_Forget')
    fields = ['memory','memory_type','memory_unit',*metrics,*(k+'_std' for k in metrics),
              'status','novel_status','n_seeds','seeds','n_types','novel_n_types',
              'certified_folds','expected_folds','coverage','jobs','matrix_ids','protocol_id','source','raw_source']
    wide, body = [], []
    for sample, methods in (('published',PUBLISHED_MAIN),('local',(FULL,))):
        panel = '(a) Published VL-T5 results' if sample=='published' else '(b) Ours: validation-calibrated, pretrained VL-T5'
        block = []
        for method in methods:
            parts = []
            w = dict(method=method,measurement_source=sample,panel=panel)
            for ds in DATASETS:
                s, g = std[sample,ds,method], gen[sample,ds,method]
                parts.extend((s,g))
                mem, typ, unit = memory(method,ds)
                vals = dict(memory=mem,memory_type=typ,memory_unit=unit,status=s['status'],
                            novel_status=short_status(g['status']),n_seeds=s.get('n_seeds'),seeds=s.get('seeds'),
                            n_types=s.get('n_types'),novel_n_types=g.get('novel_denominator') or g['n_types'],
                            certified_folds=g.get('certified_folds'),expected_folds=g.get('expected_folds'),
                            coverage=g.get('coverage'))
                for k in metrics:
                    part = s if k in M1 else g
                    vals[k], vals[k+'_std'] = part.get(k), part.get(k+'_std')
                for k in ('protocol_id','source','raw_source','matrix_ids','jobs'):
                    vals[k] = joined(r.get(k) for r in (s,g))
                w.update({ds+'_'+k:v for k,v in vals.items()})
            for k in ('variant','implementation','evidence','population','note','protocol_id','source','raw_source'):
                w[k] = joined(r.get(k) for r in parts)
            block.append(w)
        best = {}
        for ds in DATASETS:
            for k in metrics:
                key = ds+'_'+k
                scores = [float(r[key]) for r in block if r['method']!='Joint' and r[key] is not None]
                if scores:
                    best[key] = (min if 'Forget' in k else max)(scores)
        if body:
            body.append(r'\midrule')
        body.append(span(13, panel))
        for r in block:
            cells = [tex('Ours (warm cal. top-2)' if sample=='local' else r['method'])]
            for ds in DATASETS:
                mem = r[ds+'_memory']
                mlabel = (f'{mem:,}' if isinstance(mem,int) else mem)
                if r[ds+'_memory_unit']=='features per task':
                    mlabel += '/task'
                cells.extend((mlabel,r[ds+'_memory_type']))
                for k in metrics:
                    key = ds+'_'+k
                    value = r[key]
                    if value is not None:
                        v = val(value,r[key+'_std'])
                        if sample=='published' and r['method']!='Joint' and float(value)==best.get(key):
                            v = r'\textbf{'+v+'}'
                    elif sample=='published':
                        v = '---' if r['method']=='Joint' and 'Forget' in k else 'NR'
                    else:
                        v = tex(short_status(r[ds+('_status' if k in M1 else '_novel_status')]))
                    cells.append(v)
            body.append(line(cells))
        wide.extend(block)
    name = 'table1_main_performance'
    write_csv(TABLES/(name+'.csv'), [*SHARED,'protocol_id','source','raw_source',
              *(ds+'_'+k for ds in DATASETS for k in fields)],wide)
    head = [r'\#Mem','Type',r'AP$\uparrow$',r'F$\downarrow$',r'AP$\uparrow$',r'F$\downarrow$']
    tex_table(name,
              'Continual VQA. AP is the unweighted final task mean (VQA score or WUPS); Forget (F) is the '
              'mean previous-best minus final score on old tasks. Published scores come from VQACL Table 1 '
              '(p. 6) for Joint through VQACL, QUAD Table 1 (p. 6), and SCoT Table 1 (p. 10). Bold marks '
              'the best published sequential score. Joint is offline. Ours averages Novel AP over five paired holdouts '
              '(six VQAv2 or seven NExT-QA task types); no partial mean is shown. Published denominators '
              'are retained as reported. Memory counts are total replay examples (Q: question; I: image) '
              'or per-task router features, not equal storage budgets. The panels differ in initialization '
              'and may differ in scoring; rank differences do not establish matched-scorer superiority. '
              'Ours uses a rule fitted on final validation; earlier scores are retrospective. '
              +STATUS_KEY,name,'l'+'r'*12,[
              r' & \multicolumn{6}{c}{VQAv2} & \multicolumn{6}{c}{NExT-QA} \\',
              line(['',*([r'\multicolumn{2}{c}{Memory}',r'\multicolumn{2}{c}{Standard}',r'\multicolumn{2}{c}{Novel}']*2)]),
              line(['Method',*head,*head])],body)


def table_two(rows, folds):
    write_csv(FOLD_DATA,['dataset','method','variant','population','protocol_id','measurement_source','implementation',
                         'evidence','seed','fold',*M2,'matrix_ids','source','raw_source'],folds)
    avg = primary([r for r in rows if r['measurement_source']=='published'
                   or r['population']==SCORED_POP[r['dataset']]],2)
    by_fold = defaultdict(list)
    for r in folds:
        sample, ds, method = r['measurement_source'],r['dataset'],r['method']
        if sample=='published':
            if r['evidence']!=f'{origin(method)} Table 2':
                continue
            group = GROUPS[int(r['fold'][1:])-1]
        else:
            if r['population']!=SCORED_POP[ds]:
                continue
            group = GROUPS[FOLDS[ds].index(r['fold'])]
        by_fold[sample,ds,method,group].append(r)
    scores = ('Novel_AP','Seen_AP')
    wide, body = [], []
    for ds in DATASETS:
        for sample, methods in (('published',PUBLISHED_GROUPS),('local',(FULL,))):
            panel = '(a) Published' if sample=='published' else '(b) Ours: validation-calibrated, pretrained VL-T5'
            if body:
                body.append(r'\midrule')
            body.append(span(7,DS_LABEL[ds]+': '+panel))
            for method in methods:
                r = avg[sample,ds,method]
                w = dict(r, panel=panel, status=short_status(r['status']))
                if sample=='local':
                    w['seen_denominator'] = w['novel_denominator'] = r['n_types']
                cells = [tex('Ours (warm cal. top-2)' if sample=='local' else method)]
                for group in GROUPS:
                    points = by_fold[sample,ds,method,group]
                    if sample=='published':
                        require(len(points)==1, f'{ds}/{method}/{group}: need one printed pair')
                    for k in scores:
                        w[group+'_'+k] = (points[0][k] if sample=='published' else
                                          mean(p[k] for p in points) if points else None)
                    cells.append(' / '.join(val(w[group+'_'+k]) for k in scores) if points else '---')
                for k in scores:
                    w['Avg_'+k] = r[k]
                if sample=='published' or r['n_seeds']:
                    cells.append(' / '.join(val(w['Avg_'+k]) for k in scores))
                else:
                    cells.append(f"--- ({r['certified_folds']}/5; {tex(w['status'])})")
                wide.append(w)
                body.append(line(cells))
    name = 'table2_composition_groups'
    write_csv(TABLES/(name+'.csv'),['dataset',*SHARED,*(g+'_'+k for g in (*GROUPS,'Avg') for k in scores),
              'seen_denominator','novel_denominator',*META],wide)
    tex_table(name,
              'Final composition AP by held-out object group. Every pair is Novel / Seen (higher is better). '
              'Published cells and averages are transcribed, not recomputed: VQACL Table 2 (p. 7) for DER, VS, ER '
              'and VQACL; QUAD (p. 7) and SCoT (p. 11) Table 2 for their methods. Local VQAv2 uses six question types and '
              'G1--G5; NExT-QA uses seven and G0--G4. Group 1 is thus local G1 or G0, respectively. '
              'Local averages require paired seen/novel evidence for all five groups at the same seed. '
              'Groups are holdouts, not seeds. Published scorer equivalence is unverified. '
              +STATUS_KEY,name,'lrrrrrr',[line(['Method',*(f'Group-{n}' for n in range(1,6)),'Avg'])],body)


def supp_native_composition(rows):
    fields = ['dataset',*SHARED,*M2,*(k+'_std' for k in M2),*(k+'_status' for k in M2),
              'seen_denominator','novel_denominator',*META]
    native, body = [], []
    for ds in DATASETS:
        if body:
            body.append(r'\midrule')
        body.append(span(6,DS_LABEL[ds]))
        for r in rows:
            if (r['dataset'],r['measurement_source'],r['population'])!=(ds,'local','native'):
                continue
            row = dict(r, seen_denominator=r['n_types'],novel_denominator=r['n_types'])
            row.update({k+'_status':short_status(r['status']) for k in M2})
            native.append(row)
            count = f"{r['certified_folds']}/5"
            if not r['n_seeds']:
                count += ' '+tex(short_status(r['status']))
            body.append(line([tex(short_method(r['method'])),*(val(r[k],r[k+'_std']) for k in M2),count]))
    name = 'supp_table2_native_composition'
    write_csv(TABLES/(name+'.csv'),fields,native)
    tex_table(name,'Native composition on nine VQAv2 or seven NExT-QA task types. Only local matrices '
              'are used. Each metric requires five paired, equally weighted holdouts for one seed. '
              'Gap is Seen minus Novel AP in points. Novel F is previous-best minus final on older novel '
              'tasks. Coverage counts certified pairs; missing scores are not zero. '+STATUS_KEY,
              name,'lrrrrl',[line(['Method',r'Seen AP$\uparrow$',r'Novel AP$\uparrow$','Gap',
                                    r'Novel F$\downarrow$','Certified folds'])],body)


def print_ablation(rows):
    bank = {(r['method'],r['dataset']):r for r in rows}
    body = []
    for method in ABLATION:
        measured = [bank[method,ds] for ds in DATASETS]
        if method==ours('warm','sum'):
            body.append(r'\midrule')
        marks = [r'$\checkmark$' if measured[0][k] else r'$\times$'
                 for k in ('expansion','qv_warm','calibrated_top2')]
        body.append(line([tex(short_method(method)),*marks,*(val(r[k]) for r in measured for k in (*M1,'Novel_AP'))]))
    header = [r'Std AP$\uparrow$',r'Std F$\downarrow$',r'Novel AP$\uparrow$']
    tex_table('table3_ablation','Component ablation on a frozen pretrained backbone. Expansion adds one '
              'expert per task; warm initialization copies the previous query/value adapters. Calibrated top-2 '
              'uses a rule selected on final-stage validation, so earlier stage scores for Forget (F) are '
              'retrospective. The last row instead uses an uncalibrated raw sum. Novel AP requires five '
              'composition groups (six VQAv2 or seven NExT-QA types); Single LoRA has only one certified '
              'group per dataset and is not full-weight Vanilla. One seed per stream; groups are not replicates.',
              'ablation','lcccrrrrrr',[
              r' & \multicolumn{3}{c}{Components} & \multicolumn{3}{c}{VQAv2} & \multicolumn{3}{c}{NExT-QA} \\',
              line(['Configuration','Expansion','Q/V warm','Cal. top-2',*header,*header])],body)


def main():
    records = collect()
    campaign = load(CAMPAIGN)['jobs']
    p1,p2,pfolds = published()
    g, folds = measured_gen(records,campaign)
    write_records(records)
    table_one(measured_main(records,campaign)+p1,g+p2)
    table_two(g+p2,folds+pfolds)
    supp_native_composition(g)
    print_ablation(ablations(records,g))
    print(f'Wrote tables 1–3, native composition, and {len(records)} source-indexed subset matrices to {HERE.relative_to(REPO)}')


if __name__ == '__main__':
    main()
