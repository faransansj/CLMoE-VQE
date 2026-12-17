"""Independent scalar/triangle checks. Do not infer missing scores or seed uncertainty."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

from typeset import MAIN_FIGURES, MAIN_TABLES, SUPP_FIGURES, SUPP_TABLES

P = Path(__file__).resolve().parents[1]
REPO=P.parents[1]
ARTIFACTS = REPO/'artifacts/yonsei-dc1'
FORWARD = ARTIFACTS/'topk-calib-20261123/banks'
ORDER = ARTIFACTS/'order-20261124'
WARM_EVAL = ARTIFACTS/'warm-eval-20261124'
STANDARD = {'vqav2': 'A-VQA-STD', 'nextqa': 'A-NQA-STD'}
CALIBRATED = 'Ours (warm, calibrated top-2)'


def check(ok, why):
    if not ok: raise ValueError(why)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def doc(path): return json.loads(path.read_bytes())


def data(path):
    with (P/path).open(newline='') as f: return list(csv.DictReader(f))


def pointer(obj, keys):
    for k in keys: obj=obj[int(k) if isinstance(obj,list) else k]
    return obj


def eq(a,b,note): check(math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=0), f'{note}: {a} != {b}')


def verify_heatmaps(rows):
    groups = {}
    for r in rows:
        path = REPO/r['source']
        key = r['dataset'], r['role']
        group = groups.setdefault(key, {})
        m = pointer(doc(path), r['field'].split('.'))
        n = int(r['stage'])
        stage = list(m)[n-1]
        column = int(r['test_task_index'])
        check((n,column) not in group, f'Duplicate heatmap position {key}/{n}/{column}')
        group[n,column] = r
        if r['test_task']=='Avg':
            check(column==len(m)+1, f'{key}: Avg is not the last column')
            eq(mean(m[stage].values()),r['plotted_score'],f'{key}/{stage}/Avg')
        elif column<=n:
            eq(m[stage][r['test_task']],r['plotted_score'],f'{key}/{stage}/{column}')
        else:
            check(not r['plotted_score'], f'{key}: future task is not masked')
    for ds,name in STANDARD.items():
        expected = {'cal','scot_public'} | {method.lower() for method in ('Vanilla','ER')
                    if (P/'results/baselines'/f'{method}-{ds}-std-all.json').is_file()}
        n = len(doc(FORWARD/name/'warm/calib.json')['profile']['tasks'])
        check({role for dataset,role in groups if dataset==ds}==expected,f'{ds}: heatmap admission')
        for role in expected:
            check(len(groups[ds,role])==n*(n+1),f'{ds}/{role}: incomplete heatmap')


def verify_memory(rows):
    keys, hashes = set(), {}
    for r in rows:
        ds, role, budget, metric = r['dataset'], r['role'], int(r['budget']), r['metric']
        key = ds, role, budget, metric
        check(key not in keys,f'Duplicate memory data: {key}')
        keys.add(key)
        replay = role in ('scot_public','scot_paper')
        check(r['unit']==('replay_examples' if replay else 'router_features_per_task'),f'{key}: memory unit')
        path = REPO/r['source']
        if path not in hashes:
            hashes[path] = sha(path)
        check(hashes[path]==r['source_sha256'],f'{key}: memory source SHA')
        field = [k.replace('~1','/').replace('~0','~') for k in r['field'].lstrip('/').split('/')]
        eq(pointer(doc(path),field),r['value'],key)
    for (ds,name), budgets in zip(STANDARD.items(), ((100,200,300,400,500),(12,25,37,50,62))):
        roles = {'cold'}
        summary = WARM_EVAL/f'warm-{name}-memory/evaluation-summary.json'
        if summary.is_file() and doc(summary).get('ok') is True:
            roles.add('warm')
        expected = {(ds,role,b,metric) for role in roles for b in budgets for metric in ('AP','Forget')}
        if ds=='vqav2':
            expected |= {(ds,role,b,metric) for role in ('scot_public','scot_paper')
                         for b in range(1000,5001,1000) for metric in ('AP','Forget')}
        check({k for k in keys if k[0]==ds}==expected,f'{ds}: memory census')


def manuscript_cells(by_id):
    t1 = data('tables/table1_main_performance.csv')
    t2 = data('tables/table2_composition_groups.csv')
    t3 = data('tables/table3_ablation.csv')
    for table in (t1,t2):
        check(all(r['measurement_source']=='published' or
                  (r['measurement_source']=='local' and r['method']==CALIBRATED) for r in table),
              'Main comparisons admit only published baselines and calibrated Ours')
    main, = [r for r in t1 if r['measurement_source']=='local' and r['method']==CALIBRATED]
    for ds,ap,forget,novel,seen in [('vqav2',46.145,.028,43.813,45.590),
                                  ('nextqa',34.742,.058,37.111,37.644)]:
        show = lambda x: f'{float(x):.3f}'
        check((show(main[ds+'_AP']),show(main[ds+'_Forget']))==(show(ap),show(forget)),ds+'/T1')
        group, = [r for r in t2 if r['dataset']==ds and r['measurement_source']=='local'
                  and r['method']==CALIBRATED]
        check(group['certified_folds']=='5' and
              (show(group['Avg_Novel_AP']),show(group['Avg_Seen_AP']))==(show(novel),show(seen)),ds+'/T2')
        eq(main[ds+'_Novel_AP'],group['Avg_Novel_AP'],ds+'/T1–T2 Novel')
        ab, = [r for r in t3 if r['dataset']==ds and r['row_kind']=='cell' and r['method']==CALIBRATED]
        for k in ('AP','Forget','Novel_AP'):
            eq(ab[k],main[ds+'_'+k],ds+'/T1–T3 '+k)
    quad, = [r for r in t2 if (r['dataset'],r['measurement_source'],r['method'])==('nextqa','published','QUAD')]
    check(quad['Avg_Novel_AP']=='33.21','QUAD printed average was altered')
    for r in t2:
        if r['measurement_source']=='local' and r['certified_folds']!='5':
            check(all(r[k] in ('','NA') for k in ('Avg_Novel_AP','Avg_Seen_AP')),r['method']+'/partial T2')
    for r in t3:
        if r['row_kind']=='cell':
            ref = by_id[r['matrix_ids']]
            for k in ('AP','Forget','acquisition'):
                eq(r[k], ref[k], r['method']+'/T3')
    order = data('tables/supp_table5_task_order.csv')
    for ds,name in STANDARD.items():
        for init in ('cold','warm'):
            source = doc(FORWARD/name/init/'calib.json')
            for decoder in ('hard','cal'):
                row, = [r for r in order if (r['dataset'],r['init'],r['decoder'],r['order'])==(ds,init,decoder,'forward')]
                for k in ('AP','Forget'):
                    eq(row[k],source['cells'][decoder]['metrics']['all'][k],f'{ds}/{init}/{decoder}/S5')
    return order


def marker(folder, pattern, text):
    return any(text in p.read_text(errors='replace') for p in folder.glob(pattern))


def verify_new_experiments(order_rows, strict):
    warm = trained = reverse = 0
    for name in ('A-VQA-STD','A-VQA-COMP-G1','A-NQA-STD','A-NQA-COMP-G0'):
        for mode,size in [('memory',5),('routing',6)]:
            path = WARM_EVAL/f'warm-{name}-{mode}/evaluation-summary.json'
            if not path.is_file():
                continue
            report = doc(path)
            if report.get('ok') is False:
                check(bool(report.get('error')),f'{path}: failure report has no reason')
                continue
            check(report['ok'] is True and report['mode']==mode and len(report['series'])==size,str(path))
            full, = [r for r in report['series'] if r['variant']=='native' and
                     r['limit']==(report['profile']['router_memory'] if mode=='memory' else None)]
            receipt=doc(path.with_name('provenance.json'))
            check(report['evaluation_sha256']==receipt['result_sha256'],f'{path}: evaluation digest')
            check(marker(WARM_EVAL/'logs',f'warm-{name}-{mode}-summary-*.log','OURS_EVALUATION_SUMMARY_PASS'),
                  f'{path}: missing success receipt')
            if name.endswith('-STD'):
                ap = full['metrics']['all']['AP']
                eq(ap,doc(FORWARD/name/'warm/calib.json')['cells']['hard']['metrics']['all']['AP'],f'{name}/{mode}')
            warm += 1
    for ds,name in STANDARD.items():
        for init,branch in [('cold','a'),('warm','warm')]:
            tasks = doc(FORWARD/name/init/'calib.json')['profile']['tasks'][::-1]
            summary = ORDER/branch/f'summary-{name}.json'
            rows = {r['decoder']: r for r in order_rows if (r['dataset'],r['init'],r['order'])==(ds,init,'reverse')}
            check(set(rows)=={'hard','cal'},f'{ds}/{init}: reverse row census')
            if not summary.is_file():
                check(not rows['hard']['AP'] and not rows['cal']['AP'],f'{ds}/{init}: score without training certificate')
                continue
            cert = doc(summary)
            run, = cert['runs']
            check(cert['ok'] and run['ok'] and run['reload_exact'] and run['frozen_experts_unchanged'],str(summary))
            check(run['profile']['task_order']=='reverse' and run['profile']['tasks']==tasks,f'{summary}: reverse profile')
            trained += 1
            for k in ('AP','Forget'):
                eq(rows['hard'][k],run['metrics']['test']['all'][k],f'{ds}/{init}/strict reverse top-1')
            if init=='warm':
                check(marker(ORDER/'logs',f'order-warmcollect-{name}-warm-*.log','ORDER_WARM_PAIR_PASS'),str(summary))
            calibration = ORDER/'calib/banks'/name/init/'calib.json'
            if not calibration.is_file():
                check(not rows['cal']['AP'] and not rows['cal']['Forget'],f'{ds}/{init}: score without calibration')
                continue
            report = doc(calibration)
            pair = ORDER/'factorial/pairs'/f'{name}.json'
            check(report['complete'] and doc(pair)['complete'] and report['pair_sha256']==sha(pair),str(calibration))
            check(report['profile']==run['profile'] and len(report['val']['grid'])==85,str(calibration))
            check(marker(ORDER/'logs',f'order-pair-{name}-*.log','A_PAIR_COMPLETE') and
                  marker(ORDER/'logs',f'order-calib-{name}-{init}-*.log','TOPK_CALIB_COMPLETE'),str(calibration))
            for decoder in ('hard','cal'):
                row = rows[decoder]
                for k in ('AP','Forget'):
                    eq(row[k],report['cells'][decoder]['metrics']['all'][k],f'{ds}/{init}/{decoder}/S5')
            reverse += 1
    print(f'NEW_EVIDENCE: {warm}/8 warm evaluation summaries; {trained}/4 reverse training summaries; '
          f'{reverse}/4 reverse calibrated banks certified.')
    if strict:
        check(marker(ORDER/'logs','order-prepare-*.log','ORDER_PREPARE_PASS'),'Order preparation did not pass')
        check(warm==8 and reverse==4,'New experiment census is incomplete; not an integrated release')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--require-new-results', action='store_true')
    args = cli.parse_args()
    sources=doc(P/'results/table_matrix_sources.json'); metrics=data('results/run_metrics.csv')
    check(len(metrics)==len(sources)==len({r['matrix_id'] for r in metrics}), 'Duplicate/missing metrics')
    matrices={}; hashes={}
    for r in metrics:
        key=r['matrix_id']; src=sources[key]; p=REPO/src['source']; tasks=src['tasks']; kept=tasks if src['subset']=='all' else tasks[1:]
        if p not in hashes: hashes[p]=sha(p)
        check(hashes[p]==src['source_sha256'],str(p)); m=pointer(doc(p),src['json_pointer'].strip('/').split('/')); matrices[key]=m
        final=m[tasks[-1]]
        eq(mean(final[t] for t in kept),r['AP'],key+'/AP')
        eq(mean(max(m[s][t] for s in tasks[tasks.index(t):-1])-final[t] for t in kept[:-1]),r['Forget'],key+'/Forget')
        eq(mean(final[t]-m[t][t] for t in kept[:-1]),r['BWT'],key+'/BWT')
    cells=data('results/task_matrices.csv');unique=set()
    for r in cells:
        key=(r['matrix_id'],r['stage'],r['task']);check(key not in unique,key);unique.add(key);eq(matrices[key[0]][key[1]][key[2]],r['score'],key)
    check(len(unique)==sum(len(row) for m in matrices.values() for row in m.values()),'Missing raw cell')
    f1 = data('results/supp_figure1_accuracy_curve.csv')
    f2 = [r for stem in (MAIN_FIGURES[0],SUPP_FIGURES[1]) for r in data(f'results/{stem}.csv')]
    memory = data('results/figure2_memory_sensitivity.csv')
    f3 = data('results/figure3_sensitivity.csv')
    for r in f1:
        m = pointer(doc(REPO/r['source']),r['field'].split('.'))
        stage = list(m)[int(r['stage'])-1]
        eq(mean(m[stage].values()),r['ap'],r['source'])
    verify_heatmaps(f2)
    verify_memory(memory)
    for ds in ('vqav2','nextqa'):
        tests=[r for r in f3 if r['dataset']==ds and r['split']=='test']; dev=[r for r in f3 if r['dataset']==ds and r['split']=='validation']
        check(len(dev)==len({r['rule'] for r in dev})==85 and len(tests)==3,ds+'/rule count'); src=doc(REPO/tests[0]['source']); rules={r['rule']:r for r in src['val']['grid']}
        for r in dev: eq(rules[r['rule']]['objective'],r['ap'],ds+'/validation')
        for r in tests: eq(src['cells'][r['field'].split('.')[-1]]['metrics']['all']['AP'],r['ap'],ds+'/test')
        check([r['rule'] for r in tests if r['chosen']=='True']==[src['val']['chosen']['rule']],ds+'/selection')
        required={'hard','cal','scot_paper','scot_public'}
        if list((P/'results/baselines').glob(f'ER-{ds}-std-all.json')): required.add('er')
        if list((P/'results/baselines').glob(f'Vanilla-{ds}-std-all.json')): required.add('vanilla')
        check({r['role'] for r in f1 if r['dataset']==ds}==required,ds+'/curve admission')
    by_id={r['matrix_id']:r for r in metrics}
    for r in data('tables/table1_main_performance.csv'):
        for ds in ('vqav2','nextqa'):
            standard = [by_id[i] for i in r[ds+'_matrix_ids'].split(';')
                        if i in by_id and by_id[i]['fold']=='NA' and by_id[i]['subset']=='all']
            if len(standard)==1:
                for k in ('AP','Forget'):
                    eq(r[ds+'_'+k],standard[0][k],standard[0]['matrix_id']+'/Table1')
                check(r[ds+'_AP_std']=='NA',standard[0]['matrix_id']+'/single-seed SD')
    for r in data('tables/supp_table2_native_composition.csv'):
        if r['Seen_AP']!='NA' and r['Novel_AP']!='NA':
            eq(float(r['Seen_AP'])-float(r['Novel_AP']),r['Gap'],r['method']+'/gap')
        if r['measurement_source']!='local': continue
        if r['certified_folds']!='5':
            check(r['Seen_AP']==r['Novel_AP']=='NA',r['method']+'/partial')
            continue
        ids=r['matrix_ids'].split(';')
        metric='AP' if r['population']=='native' else 'supplementary_6type_AP'
        for s in ('seen','novel'):
            group=[by_id[i] for i in ids if by_id[i]['subset']==s]
            check(len({x['fold'] for x in group})==5,r['method']+'/coverage')
            eq(mean(float(x[metric]) for x in group),r[s.title()+'_AP'],r['method']+'/Table2')
    order = manuscript_cells(by_id)
    verify_new_experiments(order,args.require_new_results)
    for r in data('tables/table4_efficiency.csv'):
        if r['latency_receipt']=='NA': continue
        receipt=doc(REPO/r['latency_receipt']); modes=receipt['records']
        mode='cal' if 'calibrated' in r['method'] else 'hard' if 'hard' in modes else next(iter(modes))
        samples=modes[mode]
        check(receipt['answers_match'] and receipt['checkpoint_sha256']==r['checkpoint_sha256'],r['method']+'/latency provenance')
        eq(1000*sum(x['seconds'] for x in samples)/sum(x['n'] for x in samples),r['final_decode_batched_ms_per_question'],r['method']+'/latency')
    files=[]
    for stem in (*MAIN_TABLES,*SUPP_TABLES):
        files.extend(P/'tables'/(stem+'.'+e) for e in ('csv','tex'));check(len(data('tables/'+stem+'.csv'))>1,stem)
    for stem in (*MAIN_FIGURES,*SUPP_FIGURES):
        files.extend(P/'figures'/(stem+'.'+e) for e in ('png','pdf','svg','txt')); files.append(P/'results'/(stem+'.csv'))
        check((P/'figures'/(stem+'.pdf')).read_bytes()[:5]==b'%PDF-',stem)
    examples = data('results/qualitative_examples.csv')
    check(Counter(r['dataset'] for r in examples)=={'vqav2':10,'nextqa':13},'Qualitative example census')
    switched = [r for r in examples if r['dataset']=='nextqa' and 'additional expert switches' in r['selection_rule']]
    check(len(switched)==5 and all(r['top1_expert']!=r['cal_expert'] for r in switched),'Expert-switch example selection')
    check(all(all(r[k] for k in ('gold','cold','single','warm_top1','warm_cal')) for r in examples),
          'Missing answers in qualitative dataset')
    files.extend(P/'results'/name for name in
                 ('qualitative_examples.csv','ablation_standard.csv','ablation_composition.csv'))
    for name in ('published_results.csv','protocol_matrix.csv','source_discrepancies.md'): files.append(P/'sources'/name)
    check(all(f.stat().st_size for f in files),'empty release artifact')
    (P/'results/release_sha256.json').write_text(json.dumps({str(f.relative_to(P)):sha(f) for f in files},indent=2)+'\n')
    print(f'RELEASE_PASS: {len(metrics)} matrix records; {len(cells)} numeric cells; {len(f1)} curve points; {len(f2)} heatmap positions; {len(f3)} sensitivity observations; {len(files)} source/table/figure outputs pinned.')
    states=Counter(r['state'] for r in doc(P/'configs/campaign_status.json')['jobs']); print('Training snapshot, not proof that every baseline is complete:',dict(states))


if __name__=='__main__': main()
