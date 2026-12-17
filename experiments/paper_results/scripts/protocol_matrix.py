"""Source registry: join to individual cells via published source ID or measured matrix_id."""
import csv
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1]
ROOT = P.parents[1]
BASE = 'T5-base text weights preserved; native visual/vocabulary additions, SHA 8e8b2a789e026b4fd39cd8c324ef76d7b20139cf8901ded31feb75bebe136a83'
FIELDS = 'protocol_id measurement_source implementation method dataset unit fold seed population backbone initialization visual_features split scorer task_order aggregation trainable train_budget auxiliary calibration inference_task_id admission state source artifact_ref'.split()


def visual(ds):
    return {'vqav2':'Faster R-CNN / Visual Genome cached COCO regions','nextqa':'cached I3D video clips'}.get(ds,'see source protocol')


def snapshot():
    matrices = json.loads((P/'results/table_matrix_sources.json').read_bytes())
    rows = []
    for ident,r in matrices.items():
        ds, method, fold, subset = (r[k] for k in ('dataset','method','fold','subset'))
        ours = method.startswith(('Ours','Single LoRA')); n = 500 if ds=='nextqa' else 5000
        source=r['source']+'#'+r['json_pointer']; scope='composition' if fold else 'standard'
        row=dict(protocol_id='A-local-composition-native' if fold else 'A-local-standard', measurement_source='local',
                 implementation='official' if ours else 'adapted', method=method, dataset=ds, unit=ident,
                 fold=fold or 'not applicable', seed=r['seed'], population=subset, backbone='native VL-T5 (T5-base)',initialization=BASE,
                 visual_features=visual(ds), split='native test: '+('karpathy_test' if ds=='vqav2' else 'NExT-OE test'),
                 scorer='native VQA soft score' if ds=='vqav2' else 'native NExT-QA WUPS', task_order='>'.join(r['tasks']),
                 aggregation='stage triangle; final task-macro; peak-before-final Forget, diagonal BWT; composition means five paired checkpoints' if fold else 'stage triangle; final task-macro; peak-before-final Forget, diagonal BWT',
                 trainable='Q/V LoRA plus visual components of one expert; earlier experts frozen' if ours else 'full model; see same-run configuration',
                 train_budget='3 epochs per available group, uncapped; train/eval batch 80/100; BF16 training',
                 auxiliary=('bounded detached ridge feature exemplars, no answer replay; limits '+str(n//len(r['tasks']))+'/task; exact standard bytes Table 4' if ours else ('none for rehearsal' if method=='Vanilla' else f'{n} replay-item capacity; see own run for actual occupancy/bytes, not a byte-equivalent budget')),
                 calibration=('final validation rule replayed at all stages' if 'calibrated' in method else 'no adaptive validation selection in this decoding rule'),
                 inference_task_id='yes; generated-task oracle diagnostic only' if 'oracle' in method.lower() else 'no',
                 admission='diagnostic only' if 'oracle' in method.lower() else 'system comparison in same '+scope+' population; intrinsic budgets differ',
                 state='completed',source=source, artifact_ref='results/table_matrix_sources.json#'+ident)
        rows.append(row)
        if ds=='vqav2' and fold and subset in ('seen','novel'):
            rows.append(dict(row,protocol_id='A-local-composition-vqa6',population=subset+'; supplementary six tasks',aggregation='location,count,action,color,type,subcategory; task-macro, then equal-weight holdouts'))
    for r in json.loads((P/'baselines/scratch_pilots.json').read_bytes()):
        name='ER' if r['method']=='ER' else 'QUAD'
        rows.append(dict(protocol_id='local-scratch-'+name,measurement_source='local',implementation='adapted',method=r['method'],dataset='vqav2',unit=r['archive_sha256'],fold='not applicable',population='standard',backbone='native VL-T5 family',initialization='--from_scratch',visual_features=visual('vqav2'),split='karpathy_test',scorer='native VQA score',task_order='>'.join(r['tasks']),aggregation='task-macro AP, historical-best Forget',trainable='full model',train_budget='3 epochs per group; train batch '+('80' if name=='ER' else '40'),auxiliary='5000 replay capacity; ER pairs or QUAD question buffer',calibration='none',inference_task_id='no',admission='separate SCLAB3 scratch implementation; not matched pretrained',state='completed',source=r['source'],artifact_ref='baselines/scratch_pilots.json'))
    with (P/'sources/published_results.csv').open() as handle:
        published = csv.DictReader(handle)
        # One row per distinct protocol, method and dataset. The cell ledger retains every repetition and discrepancy.
        seen=set()
        for r in published:
            family,backbone,ds,kind=r['protocol_id'].split('/')[1:]
            key=(r['protocol_id'],r['method'],ds,r['implementation'],r['variant'])
            if key in seen: continue
            seen.add(key)
            row={k:r[k] for k in FIELDS if k in r and r[k]}
            row.update(measurement_source='published',unit='paper table cells (not seeds): '+r['variant'],
                       backbone=backbone, fold='see per-cell printed fold or mean',population=kind,
                       scorer=('native VQACL-family WUPS' if ds=='NExT-QA' else 'source VQA evaluation; scorer identity to local not established'),
                       aggregation=('split statistics' if kind=='split' else 'diagonal AF, final task AP' if family=='CL-MoE' else
                                    'printed group/average; see cell-specific denominator' if kind=='composition' else 'reported standard AP/forgetting, no matrix inferred'),
                       admission='cited within source protocol only; see source_discrepancies.md',state='reported',
                       source=r['pdf_url']+'#page='+r['page'],artifact_ref='filter sources/published_results.csv on protocol_id, method, variant and dataset')
            if backbone=='VL-T5' and kind!='split':
                row['visual_features']=visual('nextqa' if ds=='NExT-QA' else 'vqav2')+' (benchmark family, byte identity not established)'
                row['initialization']='paper describes no VL pretraining; exact weights unconfirmed; launcher flags are not paper receipts' if family=='VQACL' else 'exact paper-run initialization not established'
                if family in ('VQACL','SCoT','QUAD'):
                    row['train_budget']='nominal 3 epochs, batch 80, lr 1e-4; actual author-run steps and precision not verified'
                if r['method'] in ('ER','DER','VS','VQACL','QUAD','SCoT'):
                    row['auxiliary']=('500' if ds=='NExT-QA' else '5000')+' nominal replay items; reported capacity, not measured bytes; QUAD uses questions only'
            rows.append(row)
    for method, publication, bench in [('SMoLoRA','2411.13949v2.pdf','six-dataset CVIT instruction stream'),('SEMA','2403.18886v3.pdf','image class-incremental learning')]:
        rows.append(dict(protocol_id='reference/'+method,measurement_source='published',implementation='official',method=method,dataset=bench,unit='study design only',admission='different evaluation problem; no scalar in VL-T5 ranking',source='papers/'+publication,state='incompatible'))
    with (P/'sources/protocol_matrix.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,FIELDS,lineterminator='\n',restval='unconfirmed / see primary source');w.writeheader();w.writerows(rows)
    print('PROTOCOL_REGISTRY',len(rows),'records')


if __name__=='__main__': snapshot()
