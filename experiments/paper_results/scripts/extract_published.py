"""Materialize visually checked paper cells. No training, network, OCR, or metric imputation.

Run: python3 experiments/paper_results/scripts/extract_published.py
Page indices are physical (1-based). Fold IDs are printed ordinals. The digest names the
exact PDF inspected, not a claim that a rerun of the authors' software would match it.
"""
import csv
from hashlib import sha256
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
if sha256((REPO / 'scripts/ours_paper_rows.py').read_bytes()).hexdigest() != '479487600b8f53dda52ff5eae349f19bd785ccc0a6e511a6e0061a1b45078432':
    raise ValueError('Draft transcriptions changed: visually re-audit against the pinned PDFs before regenerating.')
sys.path.insert(0, str(REPO / 'scripts'))
from ours_paper_rows import PANELS  # verified draft cells, not experimental evidence

CVF = 'https://openaccess.thecvf.com/content/'
VQA = 'VQACL'
NQA = 'NExT-QA'
V2 = 'VQAv2'
DOC = {
    'vqa': (VQA, 'CVPR 2023 main', CVF + 'CVPR2023/papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf', '4d958e6b54f98fca789aaa6d29477ec9c626c466437d5b7a8f608ef9516b6165'),
    'vqas': (VQA, 'CVPR 2023 supplement', CVF + 'CVPR2023/supplemental/Zhang_VQACL_A_Novel_CVPR_2023_supplemental.pdf', '574cbf1a7bd39852f424848ff0141333946e4f9e701cd7c1585d807116e3d30f'),
    'quad': ('QUAD', '2502.04469v2', 'https://arxiv.org/pdf/2502.04469v2', '4bac2e9225eb7fa8f6babdeb499acd9e3176699dbf84287c412ddda188a447a1'),
    'clm': ('CL-MoE', '2503.00413v1', 'https://arxiv.org/pdf/2503.00413v1', '746bf97d059ebd0ccf286faa1415004f2e2cf79b6fec845a07009f86a4b676b7'),
    'clms': ('CL-MoE', 'CVPR 2025 supplement', CVF + 'CVPR2025/supplemental/Huai_CL-MoE_Enhancing_Multimodal_CVPR_2025_supplemental.pdf', '237aaca427d0d3076a7a0a2d00358210aa36f0dcda334ddb2334649f8bb3d8f2'),
    'scot': ('SCoT', 'ECCV 2026 original 6213', 'https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf', '895b39aa315543add6ec302e5890fb5367afcc1c7cc3d8631d6a058338d28924'),
    'scots': ('SCoT', 'ECCV 2026 Springer supplement', 'https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-032-37013-6_3/MediaObjects/714158_1_En_3_MOESM1_ESM.pdf', '05dedc5a865b570b22629cd49a37e54861714ce909fde424b230aa5df8b8d027'),
}
FIELDS = 'paper version pdf_url pdf_sha256 page table row column method variant protocol_id measurement_source implementation dataset subset fold metric value quantity denominator notes'.split()
TASKS = 'Recognition Location Judge Commonsense Count Action Color Type Subcategory Causal'.split()
NEXT = 'CW TN TC DL DB DC DO CH'.split()
ABBR = 'Rec. Loc. Jud. Com. Cou. Act. Col. Typ. Sub. Cau.'.split()


def draft(paper, table):
    rows = next(rows for panels in PANELS.values() for p, t, _, _, _, rows in panels if (p, t) == (paper, table))
    return [r for r in rows if r != ['']]  # panel strings have blank separators between datasets


def keyed(text):
    return [line.strip().split() for line in text.strip().splitlines()]


def emit(source, page, table, row, col, method, dataset, subset, metric, value, *, backbone='VL-T5', variant=None, fold='', quantity='table', denominator=None, note=''):
    paper, version, url, sha = DOC[source]
    section = 'composition' if subset in ('novel', 'seen') else subset
    if denominator is None:
        if subset == 'standard' and metric in ('AP', 'Forget', 'AF') and backbone != 'BLIP-2':
            denominator = str((10 if dataset == V2 else 8) - int(metric != 'AP'))
        elif source in ('vqa', 'vqas') and subset == 'novel' and metric == 'AP':
            denominator = '6' if dataset == V2 else '7'
        else:
            denominator = 'unconfirmed'
    implementation = 'unknown'
    if method == paper:
        implementation = 'official'
    elif source in ('vqa', 'vqas', 'quad') and backbone == 'VL-T5' and method in ('ER', 'DER', 'EWC', 'MAS', 'VS', 'VQACL'):
        implementation = 'adapted'  # authors describe integrating official codes into their common backbone
    if backbone == 'BLIP-2':
        note = 'Supplementary pretrained panel: Table 5 does not enumerate tasks or specify its own split/scorer. ' + note
    if method == 'DER':
        note = 'Dark Experience Replay (Buzzega et al.); not Dynamically Expandable Representation. ' + note
    if method == 'Joint':
        note = 'Offline multitask reference, not a sequential competitor. ' + note
    if metric in ('Forget', 'AF'):
        note += (' Diagonal minus final (CL-MoE §5).' if source in ('clm','clms') else ' Max pre-final minus final; lower is better.')
    return dict(zip(FIELDS, (paper,version,url,sha,page,table,row,col,method,variant or backbone,
                             f'pub/{paper}/{backbone}/{dataset}/{section}','published',implementation,dataset,subset,fold,
                             metric,value,quantity,denominator,note.strip()), strict=True))


def canonical(row):
    if row.startswith('Ours (VQACL'):
        return 'Ours', 'VQACL'
    if row == 'QUAD (Ours)':
        return row, 'QUAD'
    if row.startswith('Multitask'):
        return row, 'Joint'
    return row, row


def main_panels():
    for src, paper, page in [('vqa',VQA,6), ('quad','QUAD',6), ('scot','QUAD',10)]:
        allrows = draft(paper, 'Table 1')
        if src == 'scot':
            allrows = [(['Joint','41.32','-','40.88','-',*r[5:]] if r[0]=='Joint' else r) for r in allrows]
            allrows += [['SCoT',*'42.78 0.07 42.11 2.14 32.28 -1.90 33.94 2.04'.split()]]
        for name, *vals in allrows:
            label, method = canonical(name)
            if src == 'scot':
                label = 'Ours' if method == 'SCoT' else method
            for dataset, half in zip((V2,NQA),(vals[:4],vals[4:]),strict=True):
                forgetting = 'AF' if src == 'scot' else 'Forget'
                columns = [(s,m) for s in ('standard','novel') for m in ('AP',forgetting)]
                for (subset,metric), val in zip(columns,half,strict=True):
                    mem = ('-' if method=='Joint' else 'None' if method in ('Vanilla','EWC','MAS') else '5000' if dataset==V2 else '500')
                    yield emit(src,page,'Table 1',label,f'{dataset} / {subset} test / {metric}',method,dataset,subset,metric,val,note=f'#Mem: {mem}.' + (' Question-only.' if src=='quad' and method=='QUAD' else ' Question + image.' if src=='quad' and mem in ('5000','500') else ''))
    for src, paper, page in [('vqa',VQA,7),('quad','QUAD',7),('scot','QUAD',11)]:
        allrows = draft(paper,'Table 2')
        if src == 'scot':
            allrows = [*allrows, ['VQAv2 / SCoT',*'41.29 43.57 42.20 43.69 42.71 43.42 43.21 42.94 41.14 44.43 42.11 43.61'.split()], ['NExT-QA / SCoT',*'33.20 34.91 32.81 34.50 34.36 34.88 33.84 33.17 35.50 33.73 33.94 34.24'.split()]]
        for name,*vals in allrows:
            dataset,method = name.split(' / ')
            delta = method.startswith('+')
            row = '+Δ' if delta else 'Ours' if src in ('vqa','scot') and method==DOC[src][0] else 'QUAD (Ours)' if src=='quad' and method=='QUAD' else method
            method = 'VQACL − ER' if delta else method
            if (src,dataset,method)==('scot',V2,'VS'):
                vals[7] = '33.94'  # SCoT reprint, not 33.98 in the other two papers
            for i,v in enumerate(vals):
                fold = 'Avg' if i>=10 else f'G{i//2+1}'
                subset = ('novel','seen')[i%2]
                quantity = 'printed_delta' if delta else 'printed_mean' if fold=='Avg' else 'printed_fold'
                yield emit(src,page,'Table 2',row,f'{dataset} / {fold} / {subset.title()}',method,dataset,subset,'AP delta' if delta else 'AP',v,fold=fold,quantity=quantity)


# VQACL official supplement, Table 5/6. Standard-test terminal column, not acquisition.
VQA_TASK = keyed('''
Joint 26.70 24.29 64.94 66.30 34.80 57.89 49.32 30.95 46.02 11.95 51.64
Vanilla 7.39 4.94 22.29 32.30 0.71 12.14 12.10 10.69 27.29 15.10 14.49
EWC 6.73 8.43 27.22 47.10 0.14 12.40 1.76 10.98 31.05 11.85 15.77
MAS 30.81 8.07 25.50 4.00 31.90 32.39 26.24 24.75 19.85 2.75 20.56
ER 18.64 21.36 61.27 64.17 30.29 52.84 43.39 23.31 42.75 11.85 36.99
DER 14.55 13.83 62.88 65.16 30.96 51.19 40.51 19.04 42.87 12.55 35.35
VS 15.66 19.21 59.86 66.16 27.28 47.79 32.32 20.44 41.38 10.20 34.03
VQACL 20.47 28.02 62.55 68.61 29.35 50.66 44.45 26.36 44.65 12.60 38.77''')
NQA_TASK = keyed('''
Joint 10.84 11.62 19.47 34.96 66.73 91.73 40.25 11.76 35.92
Vanilla 7.80 7.78 10.63 10.26 16.55 18.62 11.24 12.91 11.97
EWC 8.71 9.19 11.79 9.54 20.22 17.03 14.05 13.56 13.01
MAS 5.14 1.09 6.45 4.57 14.68 89.86 16.97 5.53 18.04
ER 7.15 7.71 15.11 21.81 52.86 90.39 35.36 13.98 30.55
DER 0.83 8.32 14.41 31.89 31.06 91.17 20.30 11.39 26.17
VS 6.72 7.39 11.47 19.61 49.72 88.02 31.65 10.43 28.13
VQACL 7.48 10.32 13.39 30.52 55.61 90.72 37.43 12.68 32.27''')


def task_panel(src, page, tab, rows, columns, *, dataset=V2, backbone='VL-T5', variant=None, fixed_method=None):
    for label,*vals in rows:
        row,method = canonical(label)
        if src=='vqas' and method=='VQACL':
            row = 'Ours'
        for col,v in zip(columns,vals,strict=True):
            metric = col if col in ('AP','AF','Forget') else ('task_WUPS' if dataset==NQA else 'task_accuracy')
            yield emit(src,page,tab,row,col,fixed_method or method,dataset,'standard',metric,v,backbone=backbone,variant=variant)


def secondary_panels():
    for ds,rows,cols,tab in [(V2,VQA_TASK,TASKS,'Table 5'),(NQA,NQA_TASK,NEXT,'Table 6')]:
        yield from task_panel('vqas',4,tab,rows,cols+['AP'],dataset=ds)
    vlt5 = [r.copy() for r in VQA_TASK[1:]]
    vlt5[5][4] = '32.16'  # CL-MoE VL-T5 / VS / Commonsense, vs VQACL supplement 66.16
    for r,af in zip(vlt5,'30.15 28.38 21.97 4.80 6.58 11.68 2.90'.split(),strict=True):
        r.append(af)
    vlt5 += [['Multitask',*'42.89 38.27 75.96 73.34 38.01 66.90 56.52 47.46 53.59 22.94 - -'.split()]]
    llava = draft('CL-MoE','Table 1 (LLaVA-7B panel)')
    for bb,rows in [('VL-T5',vlt5),('LLaVA-7B',llava)]:
        yield from task_panel('clm',6,'Table 1',rows,ABBR+['AP','AF'],backbone=bb)
    ab = [('a (neither)','a'),('b (MMoE)','b'),('c (RMoE)','c'),('d (both)','d')]
    for (variant,letter),(r,*vals) in zip(ab,draft('CL-MoE','Table 2'),strict=True):
        yield from task_panel('clm',7,'Table 2',[[letter,*vals]],ABBR+['AP','AF'],backbone='LLaVA-7B',variant=variant,fixed_method='CL-MoE')
    for name,*vals in draft('CL-MoE','Table 4'):
        for (order,metric),v in zip([(o,m) for o in ('Forward','Reverse') for m in ('AP','AF')],vals,strict=True):
            yield emit('clm',8,'Table 4',name,order+' / '+metric,name,V2,'standard',metric,v,backbone='LLaVA-7B',variant=order+' task order')
    yield from task_panel('clms',2,'Table 4',draft('CL-MoE supplement','Table 4'),ABBR+['AP','AF'],backbone='LLaVA-7B',variant='Reverse task order')
    for tab,label,vals in [('Table 2','n',[
            '1 19.25 14.81 54.59 56.97 24.23 46.20 27.58 26.09 36.47 18.89 32.51 20.69',
            '2 34.32 32.48 67.08 64.96 32.94 62.22 34.68 40.13 48.00 24.42 44.12 8.40',
            '4 45.00 36.89 74.54 70.58 38.31 69.06 39.98 52.85 55.80 18.89 50.19 1.15',
            '8 46.50 37.18 75.22 71.39 40.90 69.54 43.66 52.68 55.55 20.74 51.34 -0.02']),
            ('Table 3','K',[
            '1 46.50 35.90 73.59 69.27 40.14 70.17 42.76 52.52 55.30 20.28 50.64 0.69',
            '2 46.50 37.18 75.22 71.39 40.90 69.54 43.66 52.68 55.55 20.74 51.34 -0.02',
            '3 46.48 36.47 74.73 71.07 39.66 70.03 41.37 53.59 56.23 22.58 51.22 0.30',
            '4 46.11 37.18 75.01 72.21 38.90 70.17 43.08 51.94 56.30 18.43 50.93 0.17'])]:
        for line in vals:
            n,*numbers = line.split()
            variant = f'{label}={n}'
            yield from task_panel('clms',2,tab,[[variant,*numbers]],ABBR+['AP','AF'],backbone='LLaVA-7B',variant=variant,fixed_method='CL-MoE')
            for met,v in zip(('AP','AF'),numbers[-2:],strict=True):
                yield emit('clm',8,'Table 3',variant,met,'CL-MoE',V2,'standard',met,v,backbone='LLaVA-7B',variant=variant)
    full = draft('QUAD','Tables 3–4')
    for tab,rows in [('Table 3',full[:3]),('Table 4',[*full[3:],full[2]])]:
        for variant,*vals in rows:
            label = ('QUAD (Ours)' if tab=='Table 4' and variant.startswith('QR + ACD') else variant)
            for (ds,metric),v in zip([(ds,m) for ds in (V2,NQA) for m in ('AP','Forget')],vals,strict=True):
                yield emit('quad',7,tab,label,f'{ds} / {metric}','QUAD',ds,'standard',metric,v,variant=variant,note='QUAD component intervention; question-only memory. Not a local ablation.')
    for variant,*vals in draft('VQACL','Table 3'):
        for (sub,metric),v in zip([(s,m) for s in ('standard','novel') for m in ('AP','Forget')],vals,strict=True):
            yield emit('vqa',7,'Table 3',variant,f'{sub} / {metric}','VQACL',NQA,sub,metric,v,variant=variant,fold='G1' if sub=='novel' else '')
    blip = keyed('''Vanilla 41.29 15.98
VQACL 49.80 1.18
GaB-classifier 47.65 3.61
GaB-clustering 48.40 1.40
QUAD 50.27 1.04''')
    yield from task_panel('quad',16,'Table 5',blip,['AP','Forget'],backbone='BLIP-2')
    quad_llava = [[r[0],*r[1:-1]] for r in llava if r[0] in ('Vanilla','VQACL','CL-MoE')]
    quad_llava[2][-1] = '52.96'  # same ten task cells as CL-MoE, different printed AP
    quad_llava += [['QUAD',*'35.87 33.17 66.93 62.15 34.09 61.28 35.03 38.87 48.66 25.53 44.16'.split()]]
    yield from task_panel('quad',17,'Table 6',quad_llava,ABBR+['AP'],backbone='LLaVA-7B')
    for method,metric,v in [('Vanilla','AP','36.98'),('CL-MoE','AP','51.34'),('Vanilla','AF','20.69'),('CL-MoE','AF','-0.02'),('CL-MoE','AP improvement','14.36'),('CL-MoE','AF improvement','20.71')]:
        yield emit('clm',7,'§6.1',method,metric,method,V2,'standard',metric,v,quantity='prose',backbone='LLaVA-7B')
    for ds,metric,v in [(V2,'AP','40.00'),(NQA,'AP','33.85'),(V2,'standard–novel gap','0.75'),(NQA,'standard–novel gap','0.64')]:
        yield emit('quad',6,'§4.2','QUAD',metric,'QUAD',ds,'novel',metric,v,quantity='prose')
    for ds,col,sub,v in [(V2,'Novel improvement','novel','4.60'),(V2,'Seen improvement','seen','3.81'),(NQA,'Seen improvement','seen','0.27')]:
        yield emit('quad',7,'§4.2','QUAD vs VQACL',col,'QUAD',ds,sub,'AP delta',v,quantity='prose')
    for ds,metric,v in [(V2,'AP','39.25'),(V2,'Forget','4.91'),(NQA,'AP','31.70'),(NQA,'Forget','2.91')]:
        yield emit('quad',6,'§4.2','QUAD',metric,'QUAD',ds,'standard',metric,v,quantity='prose')
    for model,method,metric,v in [('BLIP-2','QUAD','AP','50.27'),('BLIP-2','QUAD','Forget','1.04'),
                                  ('LLaVA-7B','CL-MoE','AP','52.96'),('LLaVA-7B','QUAD','task_accuracy','62.15')]:
        col = 'compositional (prose)' if metric=='task_accuracy' else metric
        yield emit('quad',16,'§13',method,col,method,V2,'standard',metric,v,backbone=model,quantity='prose')
    for ds,method,sub,metric,v in [(V2,'SCoT','standard','AP','42.78'),(V2,'Joint','standard','AP','41.32'),
                                    (NQA,'SCoT','standard','AP','32.28'),(NQA,'SCoT','standard','AF','-1.90'),
                                    (V2,'SCoT','novel','AP','42.11'),(NQA,'SCoT','novel','AP','33.94')]:
        yield emit('scot',10 if sub=='standard' else 11,'§5',method,metric,method,ds,sub,metric,v,quantity='prose')


def scot_order_and_backbone():
    orders = ('Original', 'Reverse', 'Easy to hard', 'Hard to easy', 'Interleaved')
    scores = keyed('''
42.78 0.07 32.28 -1.90
42.72 -0.74 32.29 -0.90
42.36 1.55 30.14 2.05
42.08 -0.90 30.36 0.53
42.60 0.77 32.76 -0.07''')
    for i, (order, values) in enumerate(zip(orders, scores, strict=True), 1):
        for (ds, metric), value in zip(((ds, m) for ds in (V2, NQA) for m in ('AP', 'AF')), values, strict=True):
            yield emit('scots', 13, 'Table 8', f'O{i}', f'{ds} / {metric}', 'SCoT', ds,
                       'standard', metric, value, variant=f'O{i} {order}')
    for method, memory, ap, af in keyed('''
Vanilla none 32.51 20.64
QUAD 5000 44.16 1.73
TIES none 40.21 4.82
TIES 5000 46.30 0.95
SCoT none 43.17 2.31
SCoT 5000 48.32 0.13'''):
        for metric, value in (('AP', ap), ('AF', af)):
            yield emit('scot', 15, 'Table 7A', 'SCoT (Ours)' if method == 'SCoT' else method,
                       metric, method, V2, 'standard', metric, value, backbone='LLaVA-7B',
                       variant=f'LLaVA-7B / replay {memory}', note=f'#Mem: {memory}.')


def sample_counts():
    counts = [(V2,TASKS,['131478 5579 5628','12580 611 611','160179 7126 7194','25211 1114 1100','62156 2651 2658','33633 1498 1373','50872 2322 2192','23932 1119 1089','31594 1477 1416','5868 231 200']),
              (NQA,NEXT,['13552 1928 3333','5685 895 1399','4797 663 1165','1942 295 482','2928 277 495','1378 192 365','2549 356 672','4400 683 1174'])]
    for ds,tasks,numbers in counts:
        for src,page,tab in [('vqas',2,1 if ds==V2 else 2),('quad',18,7 if ds==V2 else 8)]+([('clms',2,1)] if ds==V2 else []):
            for t,line in zip(tasks,numbers,strict=True):
                for col,v in zip(('Train','Val','Stan. Test'),line.split(),strict=True):
                    if src=='clms':
                        if col=='Val':
                            continue
                        if t=='Color' and col=='Stan. Test':
                            v = '2196'
                        col = 'Test' if col=='Stan. Test' else col
                    yield emit(src,page,'Table '+str(tab),t,col,'split statistics',ds,'split','question_count',v,backbone='LLaVA-7B' if src=='clms' else 'VL-T5',quantity='split_count',denominator='not applicable')


def render_arithmetic(rows):
    """Report exact printed-input arithmetic, never overwriting the published cells."""
    blocks = defaultdict(dict)
    for r in rows:
        if r['table']=='Table 2' and r['fold'] and r['quantity'] in ('printed_fold','printed_mean','printed_delta'):
            group = (r['paper'],r['table'],r['dataset'],r['row'],r['subset'])
            blocks[group][r['fold']] = Decimal(r['value'])
    for (paper,tab,ds,name,subset),vals in blocks.items():
        parts = [vals[f'G{i}'] for i in range(1,6)]
        calc = sum(parts)/5
        yield (paper,tab,ds,name,subset,', '.join(map(str,parts)),calc,vals['Avg'])
    task_blocks = defaultdict(list)
    for r in rows:
        if r['metric'] in ('task_accuracy','task_WUPS','AP') and r['quantity']=='table' and r['subset']=='standard':
            key = (r['paper']+' '+r['version'],r['table'],r['dataset'],r['row'],r['variant'])
            task_blocks[key].append((r['metric'],r['value']))
    for (paper,tab,ds,name,variant),items in task_blocks.items():
        parts = [Decimal(v) for m,v in items if m in ('task_accuracy','task_WUPS')]
        avg = [v for m,v in items if m=='AP' and v!='-']
        if parts and avg:
            yield (paper,tab,ds,name,variant,', '.join(map(str,parts)),sum(parts)/len(parts),Decimal(avg[0]))


def main():
    target = ROOT / 'sources'
    rows = [*main_panels(), *secondary_panels(), *sample_counts(), *scot_order_and_backbone()]
    with (target/'published_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    discrepancies = []
    for p,t,ds,name,sub,parts,calc,printed in render_arithmetic(rows):
        rounded = calc.quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
        if rounded != printed:
            discrepancies.append([p,t,ds,name,sub,parts,str(calc),str(printed),str(printed-calc)])
    with (target/'arithmetic_discrepancies.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['paper','table','dataset','row','subset_or_variant','printed_inputs','arithmetic_mean','printed_average','printed_minus_arithmetic'])
        writer.writerows(discrepancies)
    print(f'Published source cells: {len(rows)}; displayed-mean discrepancies: {len(discrepancies)}')


if __name__ == '__main__':
    main()
