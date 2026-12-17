#!/usr/bin/env python3
"""Prepare B's five complete chains; --submit requires three real smoke roots.

Train -> seen evaluation -> next train is deliberately serialized: native
CL-MoE reads the run-local mutable task.txt during both training and generation.
Preparation alone never certifies execution or creates training directories.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

from collect_llava_matrix import generation_resources, require, sha256, training_resources
from run_b_stage import TASKS


def load(path):
    return json.loads(path.read_text())


def certify_smokes(work, roots):
    require(len(roots) == 3, 'full submission requires three actual B smoke roots')
    certified = {}
    for root in roots:
        stage = root / 'stage-01-recognition'
        train_path = stage / 'stage-report.json'
        eval_path = stage / 'eval-native/evaluation-report.json'
        train, evaluation = load(train_path), load(eval_path)
        method = train['method']
        require(method in ('ours', 'clmoe', 'vanilla') and method not in certified,
                'smokes must cover ours,CLMoE,Vanilla once each')
        for report in (train, evaluation):
            require(report.get('ok') is True and report['protocol'] == 'B' and
                    report['scope'] == 'smoke' and report['diagnostic_only'] is True and
                    report['stage'] == 1 and report['direction'] == 'forward' and
                    report['method'] == method, 'not an actual first-task B smoke')
        resources, _ = training_resources(train, 1, [])
        raw = Path(train['raw_checkpoint'])
        state = load(raw / 'trainer_state.json')
        trace = [row for row in state['log_history'] if 'learning_rate' in row]
        require(state['global_step'] == 20 and [row['step'] for row in trace] == list(range(1, 21)),
                'B smoke must retain all20 actual optimizer-step LR records')
        # Native WarmupLR clamps ceil(.03*20)=1 to2 logarithmic warmup steps.
        require(all(math.isclose(row['learning_rate'], 0.0 if i == 0 else 2e-4,
                                 rel_tol=0, abs_tol=1e-15) for i, row in enumerate(trace)),
                'B smoke actual LR trace differs from native WarmupLR')
        proofs = [raw / 'provenance.json'] if method == 'ours' else [
            raw / f'native_provenance.rank{rank}.json' for rank in range(2)]
        for proof_path in proofs:
            proof = load(proof_path)
            sources = proof['source_sha256'] if method == 'ours' else proof['source_hashes']
            require(all(sha256(Path(path)) == digest for path, digest in sources.items()),
                    'source changed since the actual B smoke')
        require(evaluation['variant'] == 'native' and set(evaluation['cells']) == {'recognition'},
                'B smoke evaluated a different task/variant')
        cell = evaluation['cells']['recognition']
        full_questions = work / 'data/cl4vqa/test/test_q_recognition.json'
        questions = load(Path(cell['question_file']))
        require(questions == load(full_questions)[:50] and len(questions) == cell['questions'] == 50 and
                sha256(full_questions) == cell['source_question_sha256'] and
                sha256(Path(cell['question_file'])) == cell['evaluated_question_sha256'],
                'B smoke must use the unchanged native first50 questions')
        answers = Path(cell['answers'])
        reloaded = Path(cell['reload_proof']['answers'])
        original_rows = [json.loads(line) for line in answers.read_text().splitlines()]
        reload_rows = [json.loads(line) for line in reloaded.read_text().splitlines()]
        require(cell.get('ok') is True and cell.get('reload_exact') is True and answers != reloaded and
                sha256(answers) == cell['answers_sha256'] and
                sha256(reloaded) == cell['reload_proof']['answers_sha256'] and
                [r['question_id'] for r in original_rows] == [r['question_id'] for r in questions] and
                [(r['question_id'], r['text']) for r in original_rows] ==
                [(r['question_id'], r['text']) for r in reload_rows], 'B smoke fresh reload differs')
        generation_resources(cell, method)
        generation_resources({**cell, 'answers': str(reloaded),
                              'rank_resources': cell['reload_proof']['rank_resources']}, method)
        certified[method] = {'training': {'path': str(train_path), 'sha256': sha256(train_path)},
                             'evaluation': {'path': str(eval_path), 'sha256': sha256(eval_path)},
                             'scheduler_class': resources['scheduler_class'], 'lr_trace': trace}
    return certified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partition', choices=('suma_a6000', 'gigabyte_a6000'), default='suma_a6000')
    parser.add_argument('--smoke-root', type=Path, action='append', default=[])
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    work, runs, output = args.work_root.resolve(), args.runs_root.resolve(), args.output.resolve()
    require(runs.is_relative_to(work) and output.is_relative_to(work), 'B outputs must remain inside owned W')
    require(load(work / 'assets-llava.json').get('ok') is True, 'shared assets have not passed')
    gates = certify_smokes(work, [p.resolve() for p in args.smoke_root]) if args.smoke_root else None
    require(not args.submit or gates is not None, 'actual three-method smoke gates required before full submission')
    output.mkdir(parents=True, exist_ok=False)
    python = str(work / 'envs/llava/bin/python')
    tools = work / 'repo/scripts/yonsei_dc1/ours'
    jobs = []

    def add(key, command, dependencies=(), *, cpu=False):
        path = output / (key + '.sbatch')
        header = ['#!/bin/bash', '#SBATCH --account=ys_ms', '#SBATCH --job-name=' + key,
                  '#SBATCH --output=' + str(output / (key + '-%j.log'))]
        if cpu:
            header += ['#SBATCH --partition=dell_cpu', '#SBATCH --qos=cpu_qos',
                       '#SBATCH --cpus-per-task=4', '#SBATCH --mem=16G', '#SBATCH --time=00:30:00']
        else:
            header += ['#SBATCH --partition=' + args.partition, '#SBATCH --qos=base_qos',
                       '#SBATCH --gres=gpu:2', '#SBATCH --cpus-per-task=16',
                       '#SBATCH --mem=128G', '#SBATCH --time=0-23:00:00', '#SBATCH --exclude=node05']
        header += ['set -euo pipefail', 'export PYTHONDONTWRITEBYTECODE=1',
                   'export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8',
                   'export NCCL_P2P_DISABLE=1',
                   'export LD_LIBRARY_PATH=' + shlex.quote(str(work / 'envs/llava/lib/python3.10/site-packages/torch/lib'))
                   + ':"$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"',
                   'export PYTHONPATH=' + shlex.quote(str(work / 'repo')) + ':"${PYTHONPATH:-}"',
                   shlex.join(command)]
        path.write_text('\n'.join(header) + '\n')
        jobs.append({'id': key, 'command': command, 'sbatch': str(path),
                     'dependencies': list(dependencies), 'cpu': cpu, 'submission': None})
        return key

    for direction, method in (('forward', 'ours'), ('forward', 'clmoe'), ('forward', 'vanilla'),
                              ('reverse', 'ours'), ('reverse', 'clmoe')):
        run_id = 'B-' + ('FWD' if direction == 'forward' else 'REV') + '-' + method.upper()
        root = runs / run_id
        require(not root.exists(), 'refusing to overwrite an existing B full run: ' + str(root))
        previous = None
        for stage in range(1, 11):
            train = add(f'{run_id}-stage-{stage:02d}-train', [python, str(tools / 'run_b_stage.py'),
                '--work-root', str(work), '--run-root', str(root), '--method', method,
                '--direction', direction, '--stage', str(stage), '--scope', 'full'],
                [previous] if previous else [])
            previous = add(f'{run_id}-stage-{stage:02d}-eval', [python, str(tools / 'run_b_eval.py'),
                '--work-root', str(work), '--run-root', str(root), '--stage', str(stage)], [train])
        final = [previous]
        if direction == 'forward' and method == 'ours':
            for variant in ('oracle', 'image', 'question', 'random', 'uniform'):
                final.append(add(f'{run_id}-ABL-{variant}', [python, str(tools / 'run_b_eval.py'),
                    '--work-root', str(work), '--run-root', str(root), '--stage', '10',
                    '--variant', variant], [previous]))
        add(run_id + '-collect', [python, str(tools / 'collect_llava_matrix.py'),
            '--run-root', str(root), '--output', str(root / 'summary-B.json')], final, cpu=True)
    require(len(jobs) == 110, 'B full campaign must contain100 stage jobs,5 routing jobs,5 collectors')
    manifest = {'schema_version': 1, 'protocol': 'B', 'scope': 'configuration',
                'runs_root': str(runs), 'execution_complete': False, 'smoke_gates': gates, 'jobs': jobs}
    manifest_path = output / 'campaign-B.json'

    def persist():
        temporary = manifest_path.with_suffix('.json.tmp')
        with temporary.open('w') as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, manifest_path)

    persist()
    if args.submit:
        submitted = {}
        for job in jobs:
            command = ['sbatch', '--parsable', '--kill-on-invalid-dep=yes']
            if job['dependencies']:
                dependency = 'afterany' if job['cpu'] else 'afterok'
                command += ['--dependency=' + dependency + ':' +
                            ':'.join(submitted[d] for d in job['dependencies'])]
            command.append(job['sbatch'])
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                job['submission'] = {'failed': True, 'argv': command, 'stderr': result.stderr}
                persist()
                raise RuntimeError('B submission failed; preserve manifest and do not blindly resubmit: ' + result.stderr)
            job_id = result.stdout.strip().split(';')[0]
            job['submission'] = {'job_id': job_id, 'argv': command,
                                 'stdout': result.stdout, 'stderr': result.stderr}
            persist()
            require(job_id.isdigit(), 'unrecognized sbatch response: ' + result.stdout)
            submitted[job['id']] = job_id
    print(json.dumps({'manifest': str(manifest_path), 'planned_jobs': len(jobs),
                      'submitted_jobs': sum(j['submission'] is not None for j in jobs),
                      'execution_complete': False}), flush=True)


if __name__ == '__main__':
    main()
