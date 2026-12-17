#!/usr/bin/env python3
"""Certify all55 native CL4VQA cells and calculate CL-MoE AP/AF."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import math
import re

from run_b_stage import TASKS
from run_b_eval import generation_command, part_ranges

SPEC = importlib.util.spec_from_file_location('_ours_b_metrics', Path(__file__).resolve().parents[3] / 'ours_core/metrics.py')
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generation_resources(cell, method):
    """Read actual rank reports, not wall-time estimates or model-size proxies."""
    if 'generation_shards' in cell:
        rows, resources = verify_generation_shards(cell, method, reload=cell.get('generation_stream') == 'reload-predictions')
        merged = [json.loads(line) for line in Path(cell['answers']).read_text().splitlines()]
        require(merged == rows, 'assembled answers differ from actual ordered part answers')
        return resources
    merged = Path(cell['answers'])
    ranks = cell['rank_resources']
    require(len(ranks) == 2, 'B generation requires two actual rank reports')
    details = []
    questions = json.loads(Path(cell['question_file']).read_text())
    chunk_size = (len(questions) + 1) // 2
    rank_rows = []
    for rank, execution in enumerate(ranks):
        answers = merged.parent / f'2_{rank}.jsonl'
        proof_path = answers.with_suffix('.execution.json')
        require(json.loads(proof_path.read_text()) == execution, 'generation rank evidence changed')
        require(execution.get('ok') is True and execution['rank'] == rank and execution['world_size'] == 2,
                'failed or mismatched generation rank')
        require(execution['answers_sha256'] == sha256(answers), 'rank answers changed')
        require(execution['question_file_sha256'] == cell['evaluated_question_sha256'],
                'rank generated a different question file')
        count = len(answers.read_text().splitlines())
        rows = [json.loads(line) for line in answers.read_text().splitlines()]
        require([row['question_id'] for row in rows] ==
                [row['question_id'] for row in questions[rank * chunk_size:(rank + 1) * chunk_size]],
                'rank ordered question coverage mismatch')
        require(all(isinstance(row['text'], str) for row in rows), 'non-string generated answer')
        rank_rows.extend(rows)
        require(count == execution['answer_count'] and count > 0, 'rank coverage count mismatch')
        provenance = execution
        if method == 'ours':
            proof_path = Path(str(answers) + '.provenance.json')
            provenance = json.loads(proof_path.read_text())
            require(provenance.get('ok') is True and provenance['completed_questions'] == count,
                    'ours routing coverage did not pass')
            require(provenance['answers_sha256'] == sha256(answers), 'routed answers changed')
        routing = provenance.get('routing_seconds', 0.0)
        seconds = provenance['generation_seconds'] + routing
        require(math.isfinite(seconds) and seconds > 0, 'missing actual synchronized inference timing')
        details.append({'rank': rank, 'gpu': execution['gpu'], 'questions': count,
                        'routing_seconds': routing, 'generation_seconds': provenance['generation_seconds'],
                        'inference_seconds': seconds,
                        'peak_allocated_bytes': provenance['peak_allocated_bytes'],
                        'peak_reserved_bytes': provenance['peak_reserved_bytes'],
                        'provenance': str(proof_path), 'provenance_sha256': sha256(proof_path)})
    require(sum(row['questions'] for row in details) == cell['questions'], 'rank question totals differ')
    require(rank_rows == [json.loads(line) for line in merged.read_text().splitlines()],
            'merged answers differ from actual rank outputs')
    return {'questions': cell['questions'], 'per_rank': details,
            'inference_seconds': sum(row['inference_seconds'] for row in details),
            'inference_ms_per_question': 1000 * sum(row['inference_seconds'] for row in details) / cell['questions'],
            'timing_scope': 'CUDA-synchronized native generate plus ours routing; excludes preprocessing/decoding'}


def verify_generation_shards(cell, method, *, reload=False):
    """Certify real part files and ranks before either assembly or collection."""
    require(method == 'vanilla', 'bounded recovery is forward Vanilla only')
    require('rank_resources' not in cell, 'assembled cell must not invent aggregate two-rank provenance')
    source = Path(cell['question_file'])
    require(sha256(source) == cell['source_question_sha256'] == cell['evaluated_question_sha256'],
            'full source question JSON changed')
    questions = json.loads(source.read_text())
    require(len(questions) == cell['questions'], 'full source question count changed')
    ids = [row['question_id'] for row in questions]
    require(len(set(ids)) == len(ids), 'duplicate source question IDs')
    ranges = part_ranges(len(questions), cell['part_size'])
    shards = cell['generation_shards']
    require(len(shards) == len(ranges), 'missing or extra generation parts')
    train_path = Path(cell['training_report'])
    require(train_path.name == 'stage-report.json' and sha256(train_path) == cell['training_report_sha256'],
            'training report changed')
    train = json.loads(train_path.read_text())
    require(train.get('ok') is True and train['scope'] == 'full' and train['method'] == method and
            train['direction'] == 'forward' and train['stage'] == cell['stage'] and
            train['task'] == TASKS[cell['stage'] - 1] and cell['task'] in TASKS[:cell['stage']],
            'part training identity mismatch')
    require(source.name == f"test_q_{cell['task']}.json", 'wrong task source JSON')
    checkpoint = Path(train['checkpoint'])
    require(bool(train['checkpoint_sha256']), 'missing checkpoint integrity evidence')
    for name, expected in train['checkpoint_sha256'].items():
        require(sha256(checkpoint / name) == expected, 'trained checkpoint changed: ' + name)
    stage_root = train_path.parent
    parts_root = stage_root / 'eval-native' / cell['task'] / 'parts'
    expected_names = {f'part-{index:06d}' for index in range(len(ranges))}
    require({path.name for path in parts_root.iterdir()} == expected_names, 'unexpected or missing part directory')
    ordered, per_part, all_ranks = [], [], []
    for index, ((start, stop), shard) in enumerate(zip(ranges, shards)):
        directory = parts_root / f'part-{index:06d}'
        report_path = directory / 'part-report.json'
        stream = 'reload-predictions' if reload else 'predictions'
        require(shard['part_index'] == index and (shard['range_start'], shard['range_stop']) == (start, stop) and
                shard['stream'] == stream, 'reordered, overlapping or wrong-stream generation part')
        require(Path(shard['part_report']) == report_path and sha256(report_path) == shard['part_report_sha256'],
                'part report path or digest changed')
        part = json.loads(report_path.read_text())
        expected = {'ok': True, 'protocol': 'B', 'method': method, 'direction': 'forward',
                    'scope': 'full', 'diagnostic_only': False, 'variant': 'native',
                    'stage': cell['stage'], 'task': cell['task'], 'part_index': index,
                    'part_count': len(ranges), 'part_size': cell['part_size'],
                    'range_start': start, 'range_stop': stop, 'questions': stop - start,
                    'source_questions': len(questions), 'source_question_file': str(source),
                    'source_question_sha256': cell['source_question_sha256'],
                    'training_report': str(train_path), 'training_report_sha256': cell['training_report_sha256'],
                    'checkpoint': str(checkpoint), 'checkpoint_sha256': train['checkpoint_sha256']}
        require(all(part.get(key) == value for key, value in expected.items()), 'part metadata/training/source mismatch')
        question_path = directory / 'questions.json'
        require(Path(part['question_file']) == question_path and
                sha256(question_path) == part['evaluated_question_sha256'], 'part question file changed')
        subset = json.loads(question_path.read_text())
        require(json.dumps(subset, sort_keys=True) == json.dumps(questions[start:stop], sort_keys=True),
                'part questions differ from the exact original ordered contents')
        require(math.isfinite(part['wall_seconds']) and part['wall_seconds'] > 0 and
                part['ended_at'] >= part['started_at'], 'invalid actual part timing')
        proof = part['reload_proof'] if reload else part
        if reload:
            require(cell['stage'] == 10 and part.get('reload_exact') is True,
                    'missing final part fresh reload proof')
        answer_path = directory / stream / 'merge.jsonl'
        require(Path(proof['answers']) == answer_path and sha256(answer_path) == proof['answers_sha256'],
                'part answers changed or belong to another part/stream')
        expected_sidecars = []
        for rank in range(2):
            rank_answers = directory / stream / f'2_{rank}.jsonl'
            for path in (rank_answers, rank_answers.with_suffix('.execution.json')):
                expected_sidecars.append({'path': str(path), 'sha256': sha256(path)})
            execution = proof['rank_resources'][rank]
            native_command = generation_command('', Path('.'), checkpoint, question_path, answer_path.parent,
                                                source.parents[3], method)
            argv = native_command[native_command.index('--') + 1:] + [
                '--answers-file', str(rank_answers), '--num-chunks', '2', '--chunk-idx', str(rank)]
            require(execution['native_argv'] == argv and execution['variant'] == 'native' and
                    execution['ours_bank'] is None and execution['local_rank'] == rank and
                    execution['generator'] == 'llava.eval.CLMoE.model_vqa_cc_instruction',
                    'rank invocation differs from the unchanged native generator')
            require(execution['observer_sha256'] == sha256(Path(__file__).with_name('run_llava_generator.py')),
                    'rank observer implementation differs')
            require(execution['generation_calls'] == execution['answer_count'],
                    'rank did not generate exactly once per question')
            if reload:
                require(execution['started_at'] >= max(item['ended_at'] for item in part['rank_resources']),
                        'reload was not a subsequent fresh invocation')
        require(proof['sidecars'] == expected_sidecars, 'part answer/sidecar evidence changed')
        part_cell = {**part, **proof, 'question_file': str(question_path)}
        resources = generation_resources(part_cell, method)
        rows = [json.loads(line) for line in answer_path.read_text().splitlines()]
        if reload:
            main_rows = [json.loads(line) for line in Path(part['answers']).read_text().splitlines()]
            require([(r['question_id'], r['text']) for r in rows] ==
                    [(r['question_id'], r['text']) for r in main_rows], 'part reload answers differ')
        ordered.extend(rows)
        details = [{**item, 'part_index': index} for item in resources['per_rank']]
        all_ranks.extend(details)
        per_part.append({'part_index': index, 'range_start': start, 'range_stop': stop,
                         'questions': stop - start, 'inference_seconds': resources['inference_seconds'],
                         'worker_wall_seconds': part['wall_seconds'],
                         'part_report': str(report_path), 'part_report_sha256': shard['part_report_sha256'],
                         'per_rank': details})
    require([r['question_id'] for r in ordered] == ids, 'assembled part coverage mismatch')
    seconds = sum(item['inference_seconds'] for item in per_part)
    return ordered, {'questions': len(questions), 'per_rank': all_ranks, 'per_part': per_part,
                     'inference_seconds': seconds, 'inference_ms_per_question': 1000 * seconds / len(questions),
                     'worker_wall_seconds_sum': sum(item['worker_wall_seconds'] for item in per_part),
                     'timing_scope': 'sum of actual CUDA-synchronized generation on every part/rank; excludes preprocessing/decoding'}


def certify_cell(cell, method, *, reload_required=False):
    require(cell.get('ok') is True, 'failed native score cell')
    question_path = Path(cell['question_file'])
    require(sha256(question_path) == cell['source_question_sha256'] == cell['evaluated_question_sha256'],
            'full test JSON changed or was subsetted')
    questions = json.loads(question_path.read_text())
    answer_path, score_path = Path(cell['answers']), Path(cell['native_score'])
    require(sha256(answer_path) == cell['answers_sha256'] and sha256(score_path) == cell['score_sha256'],
            'native score/answers changed after generation')
    answers = [json.loads(line) for line in answer_path.read_text().splitlines()]
    require([r['question_id'] for r in answers] == [r['question_id'] for r in questions],
            'full ordered question coverage mismatch')
    require(len(questions) == cell['questions'], 'recorded question count mismatch')
    score = score_path.read_text()
    samples = re.search(r'^Samples: (\d+)$', score, re.MULTILINE)
    accuracy = re.search(r'^Accuracy: ([0-9]+(?:\.[0-9]+)?)%$', score, re.MULTILINE)
    require(samples is not None and int(samples.group(1)) == len(questions) and accuracy is not None,
            'native scorer coverage/format mismatch')
    value = float(accuracy.group(1))
    require(value == cell['accuracy'] and 0 <= value <= 100, 'native score value mismatch')
    resources = generation_resources(cell, method)
    if reload_required:
        require(cell.get('reload_exact') is True, 'final native row has no exact fresh-process reload')
        proof = cell['reload_proof']
        path = Path(proof['answers'])
        require(path != answer_path and sha256(path) == proof['answers_sha256'], 'reload answers changed or alias original')
        reloaded = [json.loads(line) for line in path.read_text().splitlines()]
        require([(r['question_id'], r['text']) for r in answers] ==
                [(r['question_id'], r['text']) for r in reloaded], 'fresh reload differs from the final native row')
        if 'generation_shards' in cell:
            require('generation_shards' in proof and 'rank_resources' not in proof,
                    'partitioned reload requires its own genuine generation shards')
            resources['reload'] = generation_resources({
                **cell, 'answers': str(path), 'generation_shards': proof['generation_shards'],
                'generation_stream': 'reload-predictions'}, method)
        else:
            resources['reload'] = generation_resources({
                **cell, 'answers': str(path), 'rank_resources': proof['rank_resources']}, method)
    return value, questions, answers, resources


def tensor_parameters(value, torch):
    if isinstance(value, torch.Tensor):
        return value.numel()
    if isinstance(value, dict):
        return sum(tensor_parameters(item, torch) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_parameters(item, torch) for item in value)
    return 0


def training_resources(train, index, previous_experts):
    import torch
    checkpoint = Path(train['checkpoint'])
    for name, expected in train['checkpoint_sha256'].items():
        require(sha256(checkpoint / name) == expected, 'trained checkpoint changed: ' + name)
    raw = Path(train['raw_checkpoint'])
    if train['method'] == 'ours':
        path = raw / 'provenance.json'
        proof = json.loads(path.read_text())
        require(proof.get('ok') is True and proof['world_size'] == 2, 'ours training proof failed')
        require(proof.get('scheduler_policy') == 'native_deepspeed_warmup_lr' and
                proof.get('scheduler_class') == 'deepspeed.runtime.lr_schedules.WarmupLR',
                'ours B must use the approved native WarmupLR policy')
        scheduler_class = proof['scheduler_class']
        require(proof['expert_sha256_before'] == previous_experts and
                proof['expert_sha256_after'][:-1] == previous_experts and
                len(proof['expert_sha256_after']) == index, 'old experts changed across stages')
        payload = torch.load(checkpoint / 'ours_bank.pth', map_location='cpu', weights_only=True)
        stored = tensor_parameters(payload['bank'], torch)
        require(payload['bank']['num_experts'] == index and payload['router']['memory_per_task'] == 500 and
                payload['router']['feature_dim'] == 5120, 'B bank/router configuration mismatch')
        require(stored == proof['stored_expert_parameters'], 'stored bank parameter count mismatch')
        resources = {'trainable_parameters': proof['trainable_parameters'], 'stored_parameters': stored,
                     'router_memory_bytes': proof['router_memory_bytes'],
                     'router_coefficient_bytes': proof['router_coefficient_bytes'],
                     'mean_train_microstep_seconds': proof['mean_train_microstep_seconds'],
                     'per_rank': proof['per_rank'],
                     'provenance': [{'path': str(path), 'sha256': sha256(path)}]}
        previous_experts = proof['expert_sha256_after']
    else:
        paths = [raw / f'native_provenance.rank{rank}.json' for rank in range(2)]
        proofs = [json.loads(path.read_text()) for path in paths]
        require(all(p.get('ok') is True and p['world_size'] == 2 and p['rank'] == rank
                    for rank, p in enumerate(proofs)), 'native training ranks did not pass')
        require(proofs[0]['trainable_parameter_count'] == proofs[1]['trainable_parameter_count'],
                'native rank trainable counts differ')
        require(all(p.get('engine_scheduler_class') == 'deepspeed.runtime.lr_schedules.WarmupLR'
                    for p in proofs), 'native B engine scheduler is not WarmupLR')
        scheduler_class = proofs[0]['engine_scheduler_class']
        require(all(sha256(raw / name) == item['sha256']
                    for name, item in proofs[0]['checkpoints'].items()), 'raw native checkpoint changed')
        stored = sum(tensor_parameters(torch.load(checkpoint / name, map_location='cpu', weights_only=True), torch)
                     for name in ('adapter_model.bin', 'non_lora_trainables.bin'))
        steps = sum(p['microsteps'] for p in proofs)
        require(steps > 0 and stored > 0, 'no actual training steps or saved parameters')
        resources = {'trainable_parameters': proofs[0]['trainable_parameter_count'],
                     'stored_parameters': stored, 'router_memory_bytes': 0, 'router_coefficient_bytes': 0,
                     'mean_train_microstep_seconds': sum(p['training_step_seconds'] for p in proofs) / steps,
                     'per_rank': [{'rank': p['rank'], 'gpu': p['gpu'],
                                   'peak_allocated': p['peak_allocated_bytes'],
                                   'peak_reserved': p['peak_reserved_bytes']} for p in proofs],
                     'provenance': [{'path': str(path), 'sha256': sha256(path)} for path in paths]}
    require(math.isfinite(resources['mean_train_microstep_seconds']) and
            resources['mean_train_microstep_seconds'] > 0, 'invalid actual training timing')
    resources.update(stage=index, wall_seconds=train['wall_seconds'], scheduler_class=scheduler_class,
                     scheduler_policy='native_deepspeed_warmup_lr',
                     storage_scope='saved adaptation tensors; frozen base excluded; router bytes listed separately')
    return resources, previous_experts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    first = args.run_root / 'stage-01-recognition/stage-report.json'
    if not first.is_file():
        first = args.run_root / 'stage-01-causal/stage-report.json'
    initial = json.loads(first.read_text())
    method, direction = initial['method'], initial['direction']
    tasks = TASKS if direction == 'forward' else tuple(reversed(TASKS))
    require(direction in ('forward', 'reverse') and method in ('ours', 'clmoe', 'vanilla'), 'invalid method/direction')
    require(method != 'vanilla' or direction == 'forward', 'unapproved reverse Vanilla run')
    matrix, evidence, cells, resources = {}, [], {}, []
    previous_experts = []
    final_evaluation = None
    for index, task in enumerate(tasks, 1):
        stage = args.run_root / f'stage-{index:02d}-{task}'
        train_path = stage / 'stage-report.json'
        evaluation_path = stage / 'eval-native/evaluation-report.json'
        train = json.loads(train_path.read_text())
        evaluation = json.loads(evaluation_path.read_text())
        for report in (train, evaluation):
            require(report.get('ok') is True and report.get('scope') == 'full' and report.get('diagnostic_only') is False,
                    'incomplete or diagnostic stage: ' + str(stage))
            require((report['method'], report['direction'], report['stage']) == (method, direction, index),
                    'mixed run/stage metadata: ' + str(stage))
        require(evaluation['variant'] == 'native', 'main matrix includes a routing intervention')
        require(list(evaluation['cells']) == list(tasks[:index]), 'missing, extra or reordered seen-task cells')
        stage_resources, previous_experts = training_resources(train, index, previous_experts)
        matrix[task] = {}
        inference = {}
        for test_task, cell in evaluation['cells'].items():
            value, questions, answers, cell_resources = certify_cell(cell, method, reload_required=index == 10)
            if 'generation_shards' in cell:
                require(Path(cell['training_report']) == train_path and
                        cell['training_report_sha256'] == sha256(train_path) and
                        cell['stage'] == index and cell['task'] == test_task,
                        'assembled cell belongs to another stage/task')
            matrix[task][test_task] = value
            cells[(index, test_task)] = (questions, answers)
            inference[test_task] = cell_resources
        stage_resources['inference'] = inference
        total_questions = sum(item['questions'] for item in inference.values())
        stage_resources['inference_ms_per_question'] = (
            1000 * sum(item['inference_seconds'] for item in inference.values()) / total_questions)
        resources.append(stage_resources)
        evidence.append({'stage': index, 'training': str(train_path), 'training_sha256': sha256(train_path),
                         'evaluation': str(evaluation_path), 'evaluation_sha256': sha256(evaluation_path),
                         'checkpoint_sha256': train['checkpoint_sha256']})
        final_evaluation = evaluation
    require(sum(len(row) for row in matrix.values()) == 55, 'expected complete55-cell B matrix')
    report = {'ok': True, 'protocol': 'B', 'method': method, 'direction': direction, 'scope': 'full',
              'diagnostic_only': False, 'tasks': tasks, 'matrix': matrix, 'metrics': METRICS.ap_af_diag(matrix, tasks),
              'native_score_precision': 'official output_result.jsonl percent, rounded to2 decimal places',
              'reload_exact': True, 'reload_scope': 'final full10-task row, independent fresh processes',
              'frozen_experts_unchanged': True if method == 'ours' else None,
              'resources': resources, 'evidence': evidence}
    if method == 'clmoe':
        stage = args.run_root / f'stage-02-{tasks[1]}'
        path = stage / 'momentum.json'
        inspection = json.loads(path.read_text())
        train = json.loads((stage / 'stage-report.json').read_text())
        raw = Path(train['raw_checkpoint']) / 'adapter_model.bin'
        merged = Path(train['checkpoint']) / 'adapter_model.bin'
        require(inspection['raw'] == str(raw) and inspection['merged'] == str(merged) and
                inspection['key_shape_dtype_identity'] is True, 'momentum inspection refers to different adapters')
        require(inspection['momentum_noop'] == (inspection['changed_tensor_count'] == 0),
                'momentum inspection is internally inconsistent')
        report['momentum'] = {key: inspection[key] for key in
                              ('tensor_count', 'element_count', 'changed_tensor_count', 'changed_element_count',
                               'momentum_noop', 'key_shape_dtype_identity')}
        report['momentum']['evidence'] = {'path': str(path), 'sha256': sha256(path),
                                         'raw_sha256': sha256(raw), 'merged_sha256': sha256(merged)}
    if method == 'ours' and direction == 'forward':
        ablations = {}
        for variant in ('native', 'oracle', 'image', 'question', 'random', 'uniform'):
            path = args.run_root / 'stage-10-causal' / f'eval-{variant}/evaluation-report.json'
            evaluation = final_evaluation if variant == 'native' else json.loads(path.read_text())
            require(evaluation.get('ok') is True and evaluation['scope'] == 'full' and
                    evaluation['diagnostic_only'] is False and evaluation['variant'] == variant and
                    evaluation['method'] == 'ours' and evaluation['direction'] == 'forward' and
                    evaluation['stage'] == 10 and list(evaluation['cells']) == list(tasks),
                    'missing or inconsistent final routing ablation: ' + variant)
            scores, inference = {}, {}
            for test_task, cell in evaluation['cells'].items():
                value, _, _, cell_resources = certify_cell(cell, method, reload_required=variant == 'native')
                scores[test_task], inference[test_task] = value, cell_resources
            ablations[variant] = {'scores': scores, 'AP': sum(scores.values()) / len(scores),
                                 'resources': inference,
                                 'evidence': {'path': str(path), 'sha256': sha256(path)}}
        require(ablations['native']['scores'] == matrix[tasks[-1]], 'native ablation differs from main final row')
        report['ablations'] = ablations
    if direction == 'forward':
        questions, first = cells[(1, 'recognition')]
        selected_index = next((i for i, row in enumerate(questions)
                               if row['text'].startswith('What is the weather like')), 0)
        selected = questions[selected_index]
        last = cells[(10, 'recognition')][1]
        report['qualitative'] = {'selection': 'first weather-prefix recognition test question, otherwise first question',
                                 'question_id': selected['question_id'], 'question': selected['text'], 'image': selected['image'],
                                 'reference': selected['answer'], 'stage1': first[selected_index]['text'],
                                 'final': last[selected_index]['text']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write('\n')
    print(json.dumps({'ok': True, 'cells': 55, 'reload_exact': True,
                      'metrics': report['metrics'], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
