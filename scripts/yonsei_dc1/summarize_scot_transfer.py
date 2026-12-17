#!/usr/bin/env python3
"""Authenticate saved-stage evaluations and recover SCoT Fig. 4 transfer matrices."""
import argparse
import json
import math
from pathlib import Path

from diagnose_scot_predictions import load_json, require, sha256
from run_scot_initialization_control import load_control_run
from scot_protocol import matrix_metrics


def summarize(options):
    authenticated = {}
    variants = {}
    for path in options.diagnoses:
        path = path.resolve(strict=True)
        identity = sha256(path)
        diagnosis = load_json(path)
        require(diagnosis['exit_code'] in (0, 3) and diagnosis['reload_score_agreement'] is True,
                'Stage did not finish native evaluation with matching trained-task scores')
        require(diagnosis['scope'] == 'full' and diagnosis['training_precision'] == 'bf16',
                'Transfer analysis requires uncapped BF16 full-run checkpoints')
        variant = diagnosis['variant']
        require(variant in ('public','paper'), 'Unknown helper condition')
        source = Path(diagnosis['control_run']['path']).resolve(strict=True)
        if source not in authenticated:
            inputs, provenance = load_control_run(source, options.checkpoint_stage, options.assets_stage, variant)
            authenticated[source] = (inputs, provenance, sha256(source/'provenance.json'))
        inputs, provenance, provenance_hash = authenticated[source]
        require(provenance['variant'] == variant and diagnosis['control_run']['provenance_sha256'] == provenance_hash,
                'Stage refers to another training condition')
        tasks = provenance['tasks']
        stage = diagnosis.get('evaluation_stage', tasks[-1])
        require(stage in tasks, 'Unknown evaluated stage')
        index = tasks.index(stage)
        filename = 'final_model_tv.pth' if index == len(tasks)-1 else stage+'_ft.pth'
        require(Path(diagnosis['checkpoint']).resolve(strict=True) == source/'snap'/filename,
                'Stage evaluated another checkpoint')
        require(diagnosis['checkpoint_sha256'] == provenance['artifacts_sha256']['snap/'+filename],
                'Stage checkpoint hash differs from training')
        loads = diagnosis['checkpoint_loads']
        require(len(loads) == 1 and loads[0]['strict'] is True and loads[0]['finite_tensor_contract'] is True
                and not loads[0]['missing_keys'] and not loads[0]['unexpected_keys'], 'Strict stage reload proof missing')
        policy = diagnosis['native_inference_policy']
        require(policy['added_autocast'] is False and policy['forwarded_decoding_overrides'] is False
                and policy['extra_generation_calls'] == 0, 'Native inference policy changed')
        require(diagnosis['readiness_report']['sha256'] == provenance['readiness_sha256'],
                'Stage uses different evaluation inputs')
        require(set(diagnosis['tasks']) == set(tasks), 'Stage omits evaluation tasks')
        training_matrix = load_json(source/'snap/results_matrix.json')
        scores = {}
        total = 0
        for task in tasks:
            observed = diagnosis['tasks'][task]
            expected_ids = inputs['readiness']['evaluation_subset'][task]['selected_question_ids']
            require(observed['selected_question_ids'] == expected_ids, 'Stage ordered loader coverage differs')
            generated = observed['generation_question_order']
            require(len(generated) == len(expected_ids) and set(generated) == set(expected_ids),
                    'Stage generation coverage differs')
            require([row['question_id'] for row in observed['predictions']] == generated,
                    'Stage prediction rows differ from generation order')
            score = observed['native_score']['overall']
            require(isinstance(score,(int,float)) and math.isfinite(score), 'Nonfinite stage score')
            require(diagnosis['native_result_matrix'][tasks[-1]][task] == score, 'Native matrix/scorer mismatch')
            if task in tasks[:index+1]:
                require(score == training_matrix[stage][task] and observed['score_agreement'] is True,
                        'Reevaluated learned-task score differs from original training matrix')
            else:
                require(observed['score_agreement'] is None, 'Future-task score incorrectly claimed training agreement')
            scores[task] = score
            total += len(expected_ids)
        require(total == diagnosis['selected_question_count'], 'Stage question count differs')
        require(sha256(path) == identity, 'Diagnosis changed during analysis')
        if variant not in variants:
            variants[variant] = {'training_run':str(source), 'training_provenance_sha256':provenance_hash,
                'tasks':tasks, 'seed':load_json(source/'parsed-args.json')['seed'],
                'initial_state_sha256':provenance['initialization']['model_state_sha256_before_training'],
                'matrix':{}, 'evidence':{}}
        result = variants[variant]
        require(result['training_run'] == str(source) and stage not in result['matrix'],
                'Mixed training runs or duplicate stage')
        result['matrix'][stage] = scores
        result['evidence'][stage] = {'diagnosis':str(path),'sha256':identity,'checkpoint_sha256':diagnosis['checkpoint_sha256'],
            'selected_question_count':total,'trained_task_score_comparisons':index+1,
            'future_task_scores':len(tasks)-index-1,'prediction_usefulness':diagnosis['prediction_usefulness']}
    require(set(variants) == {'public','paper'}, 'Both helper conditions are required')
    require(len({item['initial_state_sha256'] for item in variants.values()}) == 1, 'Initial states differ')
    require(set(variants['public']['matrix']) == set(variants['paper']['matrix']), 'Conditions cover different stages')
    complete = True
    for result in variants.values():
        tasks = result['tasks']
        matrix = result['matrix']
        has_all = set(matrix) == set(tasks)
        complete = complete and has_all
        require(options.stage_proof or has_all, 'Full transfer analysis requires all ten saved stages')
        result['matrix'] = {task:matrix[task] for task in tasks if task in matrix}
        result['score_count'] = sum(map(len,matrix.values()))
        result['learning_curve'] = []
        for index, stage in enumerate(tasks):
            if stage not in matrix:
                continue
            row = {'stage':stage,'stage_number':index+1,
                   'seen_task_AP':sum(matrix[stage][task] for task in tasks[:index+1])/(index+1),
                   'all_task_AP':sum(matrix[stage].values())/len(tasks),'AF':None,'BWT':None}
            if index and all(previous in matrix for previous in tasks[:index]):
                row['AF'] = sum(max(matrix[previous][task] for previous in tasks[tasks.index(task):index])
                                -matrix[stage][task] for task in tasks[:index])/index
                row['BWT'] = sum(matrix[stage][task]-matrix[task][task] for task in tasks[:index])/index
            result['learning_curve'].append(row)
        if has_all:
            triangle = {stage:{task:matrix[stage][task] for task in tasks[:index+1]} for index,stage in enumerate(tasks)}
            result['final_metrics'] = matrix_metrics(triangle,tasks)
    return {'kind':'SCoT-full-transfer-matrix','ok':True,'complete_ten_stages_per_variant':complete,
            'stage_proof_only':options.stage_proof,'original_paper_reproduction':False,
            'condition':'approved pretrained-preserving BF16, native single-seed VQAv2 standard',
            'definitions':{'rows':'training stage','columns':'evaluation task',
                'seen_task_AP':'mean over tasks learned through this stage',
                'all_task_AP':'mean over all ten tasks, including future tasks, matching Fig. 4 Avg',
                'AF':'maximum prior post-learning score minus current score, averaged over earlier tasks',
                'BWT':'current score minus acquisition-stage score, averaged over earlier tasks',
                'uncertainty':'single native seed; no confidence interval or statistical superiority claim'},
            'variants':variants}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnoses',type=Path,nargs='+',required=True)
    parser.add_argument('--checkpoint-stage',type=Path,required=True)
    parser.add_argument('--assets-stage',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage-proof',action='store_true')
    options=parser.parse_args()
    with options.output.open('x') as stream:
        try:
            report=summarize(options)
        except Exception as error:
            report={'kind':'SCoT-full-transfer-matrix','ok':False,
                    'error':{'type':type(error).__name__,'message':str(error)}}
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({'ok':report['ok'],'output':str(options.output),'error':report.get('error')}))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
