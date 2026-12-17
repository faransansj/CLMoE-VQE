#!/usr/bin/env python3
"""Generate and officially score every approved seen-task B cell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

from run_b_stage import TASKS, b_torchrun


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def merge_chunks(directory, questions):
    rows = []
    executions = []
    for rank in range(2):
        path = directory / f'2_{rank}.jsonl'
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
        proof = json.loads(path.with_suffix('.execution.json').read_text())
        if proof.get('ok') is not True or proof.get('rank') != rank:
            raise RuntimeError('native generation rank did not pass')
        executions.append(proof)
    if [row['question_id'] for row in rows] != [row['question_id'] for row in questions]:
        raise RuntimeError('merged answers do not exactly cover the ordered question JSON')
    merged = directory / 'merge.jsonl'
    with merged.open('x') as destination:
        for row in rows:
            destination.write(json.dumps(row) + '\n')
    return rows, merged, executions


def part_ranges(question_count, part_size):
    """Balanced contiguous parts bounded by part_size, with two nonempty ranks."""
    if type(question_count) is not int or type(part_size) is not int or question_count < 1 or part_size < 1:
        raise ValueError('positive integer question count and part size required')
    count = (question_count + part_size - 1) // part_size
    ranges = [(question_count * i // count, question_count * (i + 1) // count) for i in range(count)]
    if any(stop - start < 2 for start, stop in ranges):
        raise ValueError('every native two-GPU part must contain at least two questions')
    return ranges


def generation_command(python, tools, checkpoint, question_path, answers, work,
                       method, variant='native', task_index=0):
    command = b_torchrun(python) + [
        str(tools / 'run_llava_generator.py'), '--generator', 'llava.eval.CLMoE.model_vqa_cc_instruction',
        '--answers-dir', str(answers)]
    if method == 'ours':
        command += ['--ours-bank', str(checkpoint / 'ours_bank.pth'), '--variant', variant]
        if variant == 'oracle':
            command += ['--oracle-task-index', str(task_index)]
    return command + ['--', '--model-path', str(checkpoint),
                      '--model-base', '/scratch2/faransansj/CLMoE-VQE/models/vicuna',
                      '--question-file', str(question_path), '--image-folder', str(work / 'data/llava'),
                      '--temperature', '0', '--conv-mode', 'vicuna_v1']


def score_answers(python, native, environment, question_path, merged, score, count):
    subprocess.run([python, str(native / 'llava/eval/CLMoE/eval_vqav2.py'),
                    '--annotation_file', str(question_path), '--result-file', str(merged),
                    '--output-dir', str(score)], cwd=native, env=environment, check=True)
    text = score.read_text()
    samples = re.search(r'^Samples: (\d+)$', text, re.MULTILINE)
    accuracy = re.search(r'^Accuracy: ([0-9]+(?:\.[0-9]+)?)%$', text, re.MULTILINE)
    if samples is None or int(samples.group(1)) != count or accuracy is None:
        raise RuntimeError('native score report has inconsistent coverage or format')
    return float(accuracy.group(1))


def write_json(path, payload):
    with path.open('x') as destination:
        json.dump(payload, destination, indent=2, allow_nan=False)
        destination.write('\n')


def generation_proof(directory, questions):
    rows, merged, executions = merge_chunks(directory, questions)
    sidecars = []
    for rank in range(2):
        answers = directory / f'2_{rank}.jsonl'
        for path in (answers, answers.with_suffix('.execution.json')):
            sidecars.append({'path': str(path), 'sha256': digest(path)})
    return rows, {'answers': str(merged), 'answers_sha256': digest(merged),
                  'rank_resources': executions, 'sidecars': sidecars}


def run_partitioned(args, work, stage_root, train, tasks, python, native, tools, environment):
    """Scheduling-only recovery: never score a subset or alter native decoding."""
    from collect_llava_matrix import verify_generation_shards

    if (args.variant, train['scope'], train['method'], train['direction']) != ('native', 'full', 'vanilla', 'forward'):
        raise ValueError('bounded recovery is full native forward Vanilla only')
    evaluation = stage_root / 'eval-native'
    if (evaluation / 'evaluation-report.json').exists():
        raise FileExistsError(evaluation / 'evaluation-report.json')
    checkpoint = Path(train['checkpoint'])
    for name, expected in train['checkpoint_sha256'].items():
        if digest(checkpoint / name) != expected:
            raise ValueError('trained checkpoint changed: ' + name)
    started = time.time()
    report = {'ok': False, 'protocol': 'B', 'method': train['method'], 'direction': train['direction'],
              'stage': args.stage, 'scope': 'full', 'diagnostic_only': False, 'variant': 'native',
              'checkpoint': str(checkpoint), 'checkpoint_sha256': train['checkpoint_sha256'],
              'training_report': str(stage_root / 'stage-report.json'),
              'training_report_sha256': digest(stage_root / 'stage-report.json'),
              'started_at': started, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'part_size': args.part_size}
    if args.part_task is not None:
        if args.part_task not in tasks[:args.stage]:
            raise ValueError('part task is not a seen task')
        source = work / 'data/cl4vqa/test' / f'test_q_{args.part_task}.json'
        questions = json.loads(source.read_text())
        ranges = part_ranges(len(questions), args.part_size)
        if not 0 <= args.part_index < len(ranges):
            raise ValueError('part index outside deterministic partition')
        start, stop = ranges[args.part_index]
        directory = evaluation / args.part_task / 'parts' / f'part-{args.part_index:06d}'
        directory.mkdir(parents=True, exist_ok=False)
        output = directory / 'part-report.json'
        report.update(task=args.part_task, part_index=args.part_index, part_count=len(ranges),
                      range_start=start, range_stop=stop, questions=stop - start,
                      source_questions=len(questions), source_question_file=str(source),
                      source_question_sha256=digest(source))
        try:
            question_path = directory / 'questions.json'
            subset = questions[start:stop]
            write_json(question_path, subset)
            report.update(question_file=str(question_path), evaluated_question_sha256=digest(question_path))
            command = generation_command(python, tools, checkpoint, question_path,
                                         directory / 'predictions', work, train['method'])
            subprocess.run(command, cwd=native, env=environment, check=True)
            rows, proof = generation_proof(directory / 'predictions', subset)
            report.update(proof)
            report.update(reload_exact=None, reload_proof=None)
            if args.stage == 10:
                repeat = generation_command(python, tools, checkpoint, question_path,
                                            directory / 'reload-predictions', work, train['method'])
                subprocess.run(repeat, cwd=native, env=environment, check=True)
                reloaded, reload_proof = generation_proof(directory / 'reload-predictions', subset)
                if [(r['question_id'], r['text']) for r in rows] != [(r['question_id'], r['text']) for r in reloaded]:
                    raise ValueError('fresh-process checkpoint reload changed native answers')
                report.update(reload_exact=True, reload_proof=reload_proof)
            report['ok'] = True
        except BaseException:
            report['error'] = traceback.format_exc()
            raise
        finally:
            report.update(ended_at=time.time(), wall_seconds=time.time() - started)
            write_json(output, report)
            print(json.dumps({'ok': report['ok'], 'report': str(output)}), flush=True)
        return
    evaluation.mkdir(parents=True, exist_ok=True)
    output = evaluation / 'evaluation-report.json'
    report.update(cells={}, execution_mode='bounded-native-parts', generation_worker_wall_seconds_sum=0.0,
                  wall_time_scope='CPU assembly and scoring; worker wall-time sum includes loading and final reload')
    try:
        for task in tasks[:args.stage]:
            source = work / 'data/cl4vqa/test' / f'test_q_{task}.json'
            questions = json.loads(source.read_text())
            ranges = part_ranges(len(questions), args.part_size)
            cell_root = evaluation / task
            shards = []
            for index, (start, stop) in enumerate(ranges):
                part_report = cell_root / 'parts' / f'part-{index:06d}' / 'part-report.json'
                shards.append({'part_index': index, 'range_start': start, 'range_stop': stop,
                               'part_report': str(part_report), 'part_report_sha256': digest(part_report),
                               'stream': 'predictions'})
            cell = {'ok': True, 'task': task, 'stage': args.stage, 'part_size': args.part_size,
                    'question_file': str(source), 'source_question_sha256': digest(source),
                    'evaluated_question_sha256': digest(source), 'questions': len(questions),
                    'training_report': report['training_report'],
                    'training_report_sha256': report['training_report_sha256'],
                    'generation_shards': shards}
            rows, resources = verify_generation_shards(cell, train['method'])
            report['generation_worker_wall_seconds_sum'] += resources['worker_wall_seconds_sum']
            merged = cell_root / 'merge.jsonl'
            with merged.open('x') as destination:
                for row in rows:
                    destination.write(json.dumps(row) + '\n')
            cell.update(answers=str(merged), answers_sha256=digest(merged),
                        reload_exact=None, reload_proof=None)
            if args.stage == 10:
                reload_shards = [{**shard, 'stream': 'reload-predictions'} for shard in shards]
                reloaded, _ = verify_generation_shards({**cell, 'generation_shards': reload_shards},
                                                       train['method'], reload=True)
                if [(r['question_id'], r['text']) for r in rows] != [(r['question_id'], r['text']) for r in reloaded]:
                    raise ValueError('assembled fresh reload differs from full ordered answers')
                reload_merged = cell_root / 'reload-merge.jsonl'
                with reload_merged.open('x') as destination:
                    for row in reloaded:
                        destination.write(json.dumps(row) + '\n')
                cell.update(reload_exact=True, reload_proof={
                    'answers': str(reload_merged), 'answers_sha256': digest(reload_merged),
                    'generation_shards': reload_shards})
            score = cell_root / 'output_result.jsonl'
            accuracy = score_answers(python, native, environment, source, merged, score, len(questions))
            cell.update(accuracy=accuracy, native_score=str(score), score_sha256=digest(score))
            report['cells'][task] = cell
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report.update(ended_at=time.time(), wall_seconds=time.time() - started)
        write_json(output, report)
        print(json.dumps({'ok': report['ok'], 'report': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=range(1, 11), required=True)
    parser.add_argument('--variant', choices=('native', 'oracle', 'image', 'question', 'random', 'uniform'), default='native')
    parser.add_argument('--part-task', choices=TASKS)
    parser.add_argument('--part-index', type=int)
    parser.add_argument('--part-size', type=int, default=1000)
    parser.add_argument('--assemble-parts', action='store_true')
    args = parser.parse_args()
    if (args.part_task is None) != (args.part_index is None):
        parser.error('--part-task and --part-index are required together')
    if args.assemble_parts and args.part_task is not None:
        parser.error('--assemble-parts cannot be combined with a part worker')
    if args.part_size < 1:
        parser.error('--part-size must be positive')
    W = args.work_root.resolve()
    root = args.run_root.resolve()
    stages = list(root.glob(f'stage-{args.stage:02d}-*'))
    if len(stages) != 1:
        raise ValueError('exactly one matching training stage is required')
    stage_root = stages[0]
    train = json.loads((stage_root / 'stage-report.json').read_text())
    if train.get('ok') is not True:
        raise RuntimeError('training stage did not pass')
    if args.variant != 'native' and (train['method'] != 'ours' or args.stage != 10 or train['scope'] != 'full'):
        raise ValueError('approved B routing ablation uses the final full ours stage only')
    tasks = TASKS if train['direction'] == 'forward' else tuple(reversed(TASKS))
    if train['task'] != tasks[args.stage - 1]:
        raise ValueError('stage order differs from the approved direction')
    evaluation = stage_root / ('eval-' + args.variant)
    started = time.time()
    report = {'ok': False, 'protocol': 'B', 'method': train['method'], 'direction': train['direction'],
              'stage': args.stage, 'scope': train['scope'], 'diagnostic_only': train['scope'] == 'smoke',
              'variant': args.variant, 'started_at': started, 'cells': {},
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'checkpoint': train['checkpoint']}
    native = W / 'src/clmoe'
    tools = W / 'repo/scripts/yonsei_dc1/ours'
    python = str(W / 'envs/llava/bin/python')
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(native) + ':' + str(W / 'repo'), HF_HOME=str(W / 'hf_cache'),
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                       PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    environment['CUDA_HOME'] = '/opt/ohpc/pub/apps/cuda/11.8'
    environment['PATH'] = environment['CUDA_HOME'] + '/bin:' + environment['PATH']
    environment['LD_LIBRARY_PATH'] = (str(W / 'envs/llava/lib/python3.10/site-packages/torch/lib')
                                      + ':' + environment['CUDA_HOME'] + '/lib64:'
                                      + environment.get('LD_LIBRARY_PATH', ''))
    environment['CLMOE_TASK_FILE'] = str(root / 'runtime/task.txt')
    if args.assemble_parts or args.part_task is not None:
        run_partitioned(args, W, stage_root, train, tasks, python, native, tools, environment)
        return
    evaluation.mkdir(exist_ok=False)
    ckpt = Path(train['checkpoint'])
    try:
        for name, expected_hash in train['checkpoint_sha256'].items():
            if digest(ckpt / name) != expected_hash:
                raise RuntimeError('trained checkpoint changed before evaluation: ' + name)
        for task_index, task in enumerate(tasks[:args.stage]):
            cell = evaluation / task
            cell.mkdir()
            source = W / 'data/cl4vqa/test' / f'test_q_{task}.json'
            questions = json.loads(source.read_text())
            question_path = source
            if train['scope'] == 'smoke':
                if len(questions) < 50:
                    raise ValueError('native test release has fewer than50 smoke questions')
                questions = questions[:50]
                question_path = cell / 'questions-50.json'
                with question_path.open('x') as destination:
                    json.dump(questions, destination)
            command = generation_command(python, tools, ckpt, question_path, cell / 'predictions',
                                         W, train['method'], args.variant, task_index)
            subprocess.run(command, cwd=native, env=environment, check=True)
            rows, merged, executions = merge_chunks(cell / 'predictions', questions)
            reload_exact = None
            reload_proof = None
            if args.variant == 'native' and (train['scope'] == 'smoke' or args.stage == 10):
                repeat = generation_command(python, tools, ckpt, question_path, cell / 'reload-predictions',
                                            W, train['method'], args.variant, task_index)
                subprocess.run(repeat, cwd=native, env=environment, check=True)
                reloaded, reload_merged, reload_executions = merge_chunks(cell / 'reload-predictions', questions)
                reload_exact = [(r['question_id'], r['text']) for r in rows] == [(r['question_id'], r['text']) for r in reloaded]
                if not reload_exact:
                    raise RuntimeError('fresh-process checkpoint reload changed native answers')
                reload_proof = {'answers': str(reload_merged), 'answers_sha256': digest(reload_merged),
                                'rank_resources': reload_executions}
            score = cell / 'output_result.jsonl'
            accuracy = score_answers(python, native, environment, question_path, merged, score, len(questions))
            report['cells'][task] = {'ok': True, 'accuracy': accuracy, 'questions': len(questions),
                                     'question_file': str(question_path), 'source_question_sha256': digest(source),
                                     'evaluated_question_sha256': digest(question_path), 'answers': str(merged),
                                     'answers_sha256': digest(merged), 'native_score': str(score),
                                     'score_sha256': digest(score), 'reload_exact': reload_exact,
                                     'reload_proof': reload_proof,
                                     'rank_resources': executions}
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - started
        with (evaluation / 'evaluation-report.json').open('x') as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write('\n')
        print(json.dumps({'ok': report['ok'], 'report': str(evaluation / 'evaluation-report.json')}), flush=True)


if __name__ == '__main__':
    main()
