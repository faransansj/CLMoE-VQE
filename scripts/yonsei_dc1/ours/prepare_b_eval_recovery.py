#!/usr/bin/env python3
"""Prepare the full forward Vanilla stage-3 evaluation recovery, optionally admit it.

Existing stages 1..3 are inputs, never training jobs. Preparation is not execution
certification. Use a fresh output directory for each preparation; submission also
claims a persistent run-local lock, which must not be removed to retry blindly.
The operator must archive the failed stage-3 eval-native directory and establish
that the old downstream jobs are terminal before using --submit.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import traceback

from collect_llava_matrix import certify_cell, require, sha256, training_resources
from run_b_eval import part_ranges
from run_b_stage import TASKS, checkpoint


RUN_ID = 'B-FWD-VANILLA'


def load(path):
    return json.loads(path.read_text())


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_exclusive(path, text):
    with path.open('x') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(path.parent)


def persist(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fsync_directory(path.parent)


def evidence(path):
    return {'path': str(path), 'sha256': sha256(path)}


def script_lines(job, work):
    """Read actual original sbatch; reject changed resources or hidden commands."""
    path = Path(job['sbatch'])
    lines = path.read_text().splitlines()
    require(lines and lines[0] == '#!/bin/bash', 'not an original bash sbatch: ' + str(path))
    require(shlex.split(lines[-1]) == job['command'], 'original sbatch command differs from manifest')
    resources = ['#SBATCH --account=ys_ms', '#SBATCH --job-name=' + job['id'],
                 '#SBATCH --output=' + str(path.parent / (job['id'] + '-%j.log'))]
    if job['cpu']:
        resources += ['#SBATCH --partition=dell_cpu', '#SBATCH --qos=cpu_qos',
                      '#SBATCH --cpus-per-task=4', '#SBATCH --mem=16G', '#SBATCH --time=00:30:00']
    else:
        resources += ['#SBATCH --partition=suma_a6000', '#SBATCH --qos=base_qos',
                      '#SBATCH --gres=gpu:2', '#SBATCH --cpus-per-task=16',
                      '#SBATCH --mem=128G', '#SBATCH --time=0-23:00:00', '#SBATCH --exclude=node05']
    exports = ['set -euo pipefail', 'export PYTHONDONTWRITEBYTECODE=1',
               'export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8', 'export NCCL_P2P_DISABLE=1',
               'export LD_LIBRARY_PATH=' + shlex.quote(str(work / 'envs/llava/lib/python3.10/site-packages/torch/lib'))
               + ':"$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"',
               'export PYTHONPATH=' + shlex.quote(str(work / 'repo')) + ':"${PYTHONPATH:-}"']
    require(lines[1:-1] == resources + exports,
            'original sbatch resource/export pattern changed: ' + str(path))
    return lines


def original_jobs(campaign, work, root):
    require(campaign.get('protocol') == 'B' and campaign.get('schema_version') == 1,
            'expected original B campaign manifest')
    require(Path(campaign['runs_root']).resolve() / RUN_ID == root,
            'selected root is not the original forward Vanilla run')
    all_jobs = campaign['jobs']
    require(len({job['id'] for job in all_jobs}) == len(all_jobs), 'duplicate original job IDs')
    jobs = {job['id']: job for job in all_jobs if job['id'].startswith(RUN_ID + '-')}
    require(len(jobs) == 21, 'expected exactly ten original train/eval pairs and collector')
    python = str(work / 'envs/llava/bin/python')
    tools = work / 'repo/scripts/yonsei_dc1/ours'
    scripts = {}
    for stage in range(1, 11):
        for kind in ('train', 'eval'):
            key = f'{RUN_ID}-stage-{stage:02d}-{kind}'
            job = jobs[key]
            command = [python, str(tools / ('run_b_stage.py' if kind == 'train' else 'run_b_eval.py')),
                       '--work-root', str(work), '--run-root', str(root)]
            if kind == 'train':
                command += ['--method', 'vanilla', '--direction', 'forward']
            command += ['--stage', str(stage)]
            if kind == 'train':
                command += ['--scope', 'full']
            require(job['command'] == command and job['cpu'] is False,
                    'original job is not the approved full forward Vanilla command: ' + key)
            dependencies = ([f'{RUN_ID}-stage-{stage:02d}-train'] if kind == 'eval' else
                            [f'{RUN_ID}-stage-{stage - 1:02d}-eval'] if stage > 1 else [])
            require(job['dependencies'] == dependencies, 'original chain dependency changed: ' + key)
            submission = job.get('submission') or {}
            require(str(submission.get('job_id', '')).isdigit(), 'original job has no admission receipt: ' + key)
            require(submission.get('stdout', '').strip().split(';')[0] == str(submission['job_id']),
                    'original job receipt ID mismatch: ' + key)
            scripts[key] = script_lines(job, work)
    key = RUN_ID + '-collect'
    collector = jobs[key]
    require(collector['command'] == [python, str(tools / 'collect_llava_matrix.py'),
                                    '--run-root', str(root), '--output', str(root / 'summary-B.json')]
            and collector['cpu'] is True and collector['dependencies'] == [RUN_ID + '-stage-10-eval'],
            'original collector command/dependency differs')
    scripts[key] = script_lines(collector, work)
    return jobs, scripts


def certify_inputs(work, root, jobs, start):
    inputs = []
    require(load(work / 'assets-llava.json').get('ok') is True, 'shared assets have not passed')
    inputs.append(evidence(work / 'assets-llava.json'))
    for stage, task in enumerate(TASKS[:start], 1):
        stage_root = root / f'stage-{stage:02d}-{task}'
        path = stage_root / 'stage-report.json'
        train = load(path)
        require(train.get('ok') is True and train.get('protocol') == 'B' and
                train.get('scope') == 'full' and train.get('diagnostic_only') is False and
                (train['method'], train['direction'], train['stage'], train['task']) ==
                ('vanilla', 'forward', stage, task), 'uncertified completed training stage: ' + str(path))
        original = jobs[f'{RUN_ID}-stage-{stage:02d}-train']['submission']
        require(str(train['slurm_job_id']) == str(original['job_id']), 'completed training has different job provenance')
        require(Path(train['checkpoint']).resolve() == checkpoint(root, task, 'vanilla') and
                Path(train['raw_checkpoint']).resolve() == checkpoint(root, task, 'vanilla'),
                'completed Vanilla checkpoint belongs to another run')
        require(set(train['checkpoint_sha256']) ==
                {'adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin'},
                'completed Vanilla checkpoint evidence is incomplete')
        resources, _ = training_resources(train, stage, [])
        inputs.append({**evidence(path), 'checkpoint_sha256': train['checkpoint_sha256'],
                       'training_provenance': resources['provenance']})
        if stage == start:
            continue
        path = stage_root / 'eval-native/evaluation-report.json'
        report = load(path)
        require(report.get('ok') is True and report.get('protocol') == 'B' and
                report.get('scope') == 'full' and report.get('diagnostic_only') is False and
                (report['method'], report['direction'], report['stage'], report['variant']) ==
                ('vanilla', 'forward', stage, 'native'), 'earlier evaluation is not complete/full/native')
        require(str(report['slurm_job_id']) == str(jobs[f'{RUN_ID}-stage-{stage:02d}-eval']['submission']['job_id']),
                'earlier evaluation has different job provenance')
        require(Path(report['checkpoint']).resolve() == Path(train['checkpoint']).resolve(),
                'earlier evaluation used a different checkpoint')
        require(list(report['cells']) == list(TASKS[:stage]), 'earlier evaluation has missing/reordered cells')
        for test_task, cell in report['cells'].items():
            require(Path(cell['question_file']).resolve() == work / 'data/cl4vqa/test' / f'test_q_{test_task}.json',
                    'earlier cell uses a different source test JSON')
            certify_cell(cell, 'vanilla')
        inputs.append(evidence(path))
    for stage in range(start + 1, 11):
        task = TASKS[stage - 1]
        require(not (root / f'stage-{stage:02d}-{task}').exists(),
                'refusing to retrain or overwrite an existing later stage')
        require(not checkpoint(root, task, 'vanilla').parent.exists(),
                'refusing to overwrite an existing later checkpoint')
    require(not (root / 'summary-B.json').exists(), 'existing collector output must not be overwritten')
    return inputs


def submit_jobs(manifest, manifest_path, output):
    """Persist each raw receipt before parsing; never automatically retry admission."""
    receipts = output / 'receipts'
    receipts.mkdir()
    fsync_directory(output)
    ledger_path = output / 'submission-ledger.jsonl'
    with ledger_path.open('x') as ledger:
        ledger.flush()
        os.fsync(ledger.fileno())
        fsync_directory(output)

        def record(value):
            ledger.write(json.dumps(value, allow_nan=False) + '\n')
            ledger.flush()
            os.fsync(ledger.fileno())

        submitted = {}
        try:
            for index, job in enumerate(manifest['jobs']):
                command = ['sbatch', '--parsable', '--kill-on-invalid-dep=yes']
                if job['dependencies']:
                    command += ['--dependency=' + job['dependency_type'] + ':' +
                                ':'.join(submitted[key] for key in job['dependencies'])]
                command.append(job['sbatch'])
                stdout_path = receipts / f'{index:06d}.stdout'
                stderr_path = receipts / f'{index:06d}.stderr'
                attempt = {'id': job['id'], 'argv': command, 'started_at': time.time(),
                           'stdout_path': str(stdout_path), 'stderr_path': str(stderr_path)}
                job['submission'] = {**attempt, 'state': 'submitting'}
                record({'event': 'attempt', **attempt})
                persist(manifest_path, manifest)
                # Raw scheduler bytes go straight to their durable files, not to
                # a parser or a later buffered aggregate manifest first.
                with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
                    fsync_directory(receipts)
                    try:
                        result = subprocess.run(command, stdout=stdout, stderr=stderr)
                    finally:
                        stdout.flush()
                        stderr.flush()
                        os.fsync(stdout.fileno())
                        os.fsync(stderr.fileno())
                raw_stdout = stdout_path.read_bytes().decode('utf-8', errors='replace')
                raw_stderr = stderr_path.read_bytes().decode('utf-8', errors='replace')
                match = re.fullmatch(r'([0-9]+)(?:;[^\s;]+)?\s*', raw_stdout)
                job_id = match.group(1) if match else None
                accepted = result.returncode == 0 and job_id is not None
                receipt = {**attempt, 'returncode': result.returncode, 'stdout': raw_stdout,
                           'stderr': raw_stderr, 'job_id': job_id, 'ended_at': time.time(),
                           'state': 'accepted' if accepted else 'failed' if result.returncode else 'unknown'}
                record({'event': 'receipt', **receipt})
                job['submission'] = receipt
                if accepted:
                    manifest['admission']['accepted_job_ids'].append(job_id)
                    manifest['admission']['accepted_jobs'] += 1
                persist(manifest_path, manifest)
                require(accepted, 'sbatch failed or returned an unrecognized receipt; inspect ledger, never blindly resubmit')
                require(job_id not in submitted.values(), 'duplicate accepted scheduler job ID; inspect durable ledger')
                submitted[job['id']] = job_id
                print(json.dumps({'id': job['id'], 'job_id': job_id,
                                  'accepted_jobs': manifest['admission']['accepted_jobs']}), flush=True)
            manifest['admission']['complete'] = True
        except BaseException:
            manifest['admission']['error'] = traceback.format_exc()
            raise
        finally:
            persist(manifest_path, manifest)
            print(json.dumps({'manifest': str(manifest_path), 'planned_jobs': len(manifest['jobs']),
                              'accepted_jobs': manifest['admission']['accepted_jobs'],
                              'accepted_job_ids': manifest['admission']['accepted_job_ids'],
                              'admission_complete': manifest['admission']['complete'],
                              'execution_complete': False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-stage', type=int, choices=(3,), default=3)
    parser.add_argument('--part-size', type=int, default=1000)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    work, root, output = args.work_root.resolve(), args.run_root.resolve(), args.output.resolve()
    require(root.is_relative_to(work) and output.is_relative_to(work), 'recovery outputs must remain inside owned W')
    require(root.name == RUN_ID and root.is_dir(), 'recovery requires the existing full forward Vanilla run')
    require(not output.exists(), 'refusing an existing recovery output directory; use a fresh directory')
    lock = root / 'eval-recovery-submission.json'
    require(not lock.exists(), 'recovery already claimed; inspect its manifest/ledger, do not submit duplicates')
    campaign_path = args.campaign.resolve()
    campaign = load(campaign_path)
    jobs, scripts = original_jobs(campaign, work, root)
    inputs = certify_inputs(work, root, jobs, args.start_stage)
    partitions = {}
    for task in TASKS:
        source = work / 'data/cl4vqa/test' / f'test_q_{task}.json'
        questions = load(source)
        require(isinstance(questions, list), 'full test questions must be a JSON list')
        ids = [question['question_id'] for question in questions]
        require(len(set(ids)) == len(ids), 'duplicate full test question IDs: ' + task)
        partitions[task] = {**evidence(source), 'questions': len(questions),
                            'ranges': part_ranges(len(questions), args.part_size)}
    failed_eval = root / f'stage-{args.start_stage:02d}-{TASKS[args.start_stage - 1]}' / 'eval-native'
    require(not (failed_eval / 'evaluation-report.json').exists() or
            load(failed_eval / 'evaluation-report.json').get('ok') is not True,
            'refusing to repeat a successfully completed stage-3 evaluation')
    require(not args.submit or not failed_eval.exists(),
            'operator must preserve/archive failed stage-3 eval-native before admission')
    output.mkdir(parents=True, exist_ok=False)
    fsync_directory(output.parent)
    manifest = {'schema_version': 1, 'protocol': 'B', 'scope': 'configuration',
                'recovery': 'bounded-native-evaluation', 'method': 'vanilla', 'direction': 'forward',
                'run_root': str(root), 'work_root': str(work), 'start_stage': args.start_stage,
                'part_size': args.part_size, 'rank_count_per_part': 2,
                'original_campaign': evidence(campaign_path), 'inputs': inputs, 'partitions': partitions,
                'original_jobs': jobs, 'configuration_complete': False, 'execution_complete': False,
                'admission': {'requested': args.submit, 'complete': False, 'accepted_jobs': 0, 'accepted_job_ids': []},
                'submission_prerequisites': {'failed_evaluation_absent': not failed_eval.exists(),
                    'old_tail_terminal': 'operator must establish before --submit; no scheduler polling is performed'},
                'jobs': []}
    manifest_path = output / 'campaign-B-eval-recovery.json'
    persist(manifest_path, manifest)

    def add(key, command, original_key, dependencies=(), *, kind, stage=None, task=None, part_index=None):
        require(all(job['id'] != key for job in manifest['jobs']), 'duplicate recovery job key')
        path = output / (key + '.sbatch')
        lines = list(scripts[original_key])
        lines = ['#SBATCH --job-name=' + key if line.startswith('#SBATCH --job-name=') else
                 '#SBATCH --output=' + str(output / (key + '-%j.log')) if line.startswith('#SBATCH --output=') else
                 line for line in lines]
        lines.insert(1, '#SBATCH --kill-on-invalid-dep=yes')
        lines[-1] = shlex.join(command)
        write_exclusive(path, '\n'.join(lines) + '\n')
        item = {'id': key, 'command': command, 'sbatch': str(path), 'sbatch_sha256': sha256(path),
                'original_sbatch': evidence(Path(jobs[original_key]['sbatch'])),
                'dependencies': list(dependencies), 'dependency_type': 'afterany' if kind == 'collect' else 'afterok',
                'cpu': kind in ('assemble', 'collect'), 'kind': kind, 'stage': stage, 'task': task,
                'part_index': part_index, 'submission': None}
        if kind == 'part':
            item['question_range'] = partitions[task]['ranges'][part_index]
            item['part_report'] = str(root / f'stage-{stage:02d}-{TASKS[stage - 1]}' /
                                      'eval-native' / task / 'parts' / f'part-{part_index:06d}' / 'part-report.json')
        manifest['jobs'].append(item)
        return key

    try:
        previous = None
        for stage in range(args.start_stage, 11):
            train_key = f'{RUN_ID}-stage-{stage:02d}-train'
            eval_key = f'{RUN_ID}-stage-{stage:02d}-eval'
            if stage > args.start_stage:
                previous = add(train_key + '-recovery', jobs[train_key]['command'], train_key,
                               [previous], kind='train', stage=stage)
            part_keys = []
            for task in TASKS[:stage]:
                for index in range(len(partitions[task]['ranges'])):
                    command = jobs[eval_key]['command'] + ['--variant', 'native', '--part-task', task,
                               '--part-index', str(index), '--part-size', str(args.part_size)]
                    part_keys.append(add(f'{eval_key}-{task}-part-{index:06d}', command, eval_key,
                                         [previous] if previous else [], kind='part', stage=stage,
                                         task=task, part_index=index))
            command = jobs[eval_key]['command'] + ['--variant', 'native', '--assemble-parts',
                                                  '--part-size', str(args.part_size)]
            previous = add(eval_key + '-assemble', command, RUN_ID + '-collect', part_keys,
                           kind='assemble', stage=stage)
        key = RUN_ID + '-collect'
        add(key + '-recovery', jobs[key]['command'], key, [previous], kind='collect')
        manifest['planned_counts'] = {kind: sum(job['kind'] == kind for job in manifest['jobs'])
                                      for kind in ('train', 'part', 'assemble', 'collect')}
        manifest['configuration_complete'] = True
        persist(manifest_path, manifest)
        if args.submit:
            # O_EXCL across all output directories protects against two concurrent
            # preparations admitting the same recovered tail. Keep it on failure.
            write_exclusive(lock, json.dumps({'manifest': str(manifest_path), 'created_at': time.time(),
                                             'original_campaign': manifest['original_campaign']}) + '\n')
            submit_jobs(manifest, manifest_path, output)
        else:
            print(json.dumps({'manifest': str(manifest_path), 'planned_jobs': len(manifest['jobs']),
                              'planned_counts': manifest['planned_counts'], 'accepted_jobs': 0,
                              'accepted_job_ids': [], 'execution_complete': False}), flush=True)
    except BaseException:
        manifest['error'] = traceback.format_exc()
        persist(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
