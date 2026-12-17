"""Certify one complete standard-plus-five-fold native panel, without combining its protocols."""
import argparse
from pathlib import Path
import json

from replay_trace import sha,require


def collect(root, dataset):
    if dataset == 'vqav2':
        names = ['A-VQA-STD',*[f'A-VQA-COMP-G{i}' for i in range(1,6)]]
    elif dataset == 'nextqa':
        names = ['A-NQA-STD',*[f'A-NQA-COMP-G{i}' for i in range(5)]]
    else:
        raise ValueError('Unknown dataset')
    stages = 10 if dataset == 'vqav2' else 8
    populations = json.loads((root/'population.json').read_text())['runs']
    certs = {}; union = set(); exposures = 0
    for name in names:
        p = root/'pairs'/(name+'.json'); mirror = root/'workstation-pairs'/p.name; trace = root/'trace-replays'/p.name
        pair = json.loads(p.read_text()); replay = json.loads(trace.read_text()); cfg = pair['profile']; expected = populations[name]
        require(cfg == expected['profile'] and cfg['dataset'] == dataset and len(cfg['tasks']) == stages and cfg['scope'] == 'full', 'Unexpected native profile')
        require(pair['complete'] is True and sha(p) == sha(mirror) and replay['complete'] and replay['paired_stage0_control_verified'], 'Uncertified paired stream')
        require(set(pair['cells']) == {'base','warm','top2','both','top2_mean','both_mean'} and [b['init'] for b in replay['banks']] == ['cold','warm'], 'Incomplete factorial')
        jobs = {}
        for bank in replay['banks']:
            init = bank['init']; src = pair['source'][init]
            require(bank['run_id'] == name and src['bank_sha256'] == bank['bank_sha256'] and len(src['stages']) == len(bank['stages']) == stages,'Traces not anchored to native bank')
            require([s['decisions_sha256'] for s in src['stages']] == [r['trace_sha256'] for r in bank['stages']], 'Stage trace checksum mismatch')
            require(bank['rows'] == expected['full_native_prediction_exposures'] and bank['final_all_lengths']['n'] == expected['final_question_counts']['all'], 'Unexpected final/trajectory exposures')
            job = src['job']; require(job not in union,'Duplicate bank job'); union.add(job); jobs[init] = job
            exposures += bank['rows']
        certs[name] = {'fold':cfg['fold'],'native_seed':cfg['seed'],'pair_path':str(p.relative_to(root)),'pair_sha256':sha(p),
                       'trace_replay_path':str(trace.relative_to(root)),'trace_replay_sha256':sha(trace),'bank_jobs':jobs,
                       'native_task_denominators':expected['final_native_task_denominators'],'final_test_question_counts':expected['final_question_counts']}
    return {'complete':True,'dataset':dataset,'streams':certs,'stages_per_bank':stages,'bank_count':len(union),
            'total_trace_rows_across_banks_and_native_groups':exposures,'note':'Groups repeat test observations of the full loader under their own native batching; not independent test cases.'}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('dataset',choices=['vqav2','nextqa']);o=p.parse_args()
    obj=collect(o.study,o.dataset)
    with (o.study/(o.dataset+'-panel-complete.json')).open('x') as f:
        json.dump(obj,f,indent=2);f.write('\n')
    print('A_DATASET_CERTIFIED',o.dataset,obj['bank_count'],obj['total_trace_rows_across_banks_and_native_groups'])
