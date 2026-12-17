#!/usr/bin/env python3
"""Write the complete C sbatch DAG and per-job readiness, optionally submit.

--work-root W --output DIR [--partition suma_a6000|gigabyte_a6000]
[--submit smoke|full]. Preparation never claims execution success. Full
submission requires three completed actual C smokes, submits only asset-ready
jobs with ready dependencies, and records all held jobs (including ImageNet /
Places). Re-run into a new output directory after resolving blocked assets;
completed reports are linked, never overwritten/retrained.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from c_protocol import (DATASETS, METHODS, MODES, TASKS, ZERO_SHOT, annotation,
    assets_gate, dump, embedding_gate, evidence, load, require, run_id, run_root, stage_name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--partition', choices=('suma_a6000', 'gigabyte_a6000'), default='suma_a6000')
    p.add_argument('--submit', choices=('smoke', 'full'))
    a = p.parse_args()
    W = a.work_root.resolve()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    tools = W / 'repo/scripts/yonsei_dc1/ours'
    python = str(W / 'envs/llava/bin/python')
    jobs = []
    coverage_cache, embedding_cache = {}, {}

    def gate(mode, dataset, train=False, shot=None):
        key = mode, dataset, train, shot
        if key not in coverage_cache:
            try:
                coverage_cache[key] = {'ok': True, 'evidence': assets_gate(W, *key)}
            except (OSError, ValueError, KeyError) as error:
                coverage_cache[key] = {'ok': False, 'reason': str(error)}
        return coverage_cache[key]

    def add(mode, method, index, kind, scope='full', shot=None):
        identity = run_id(mode, method) + ('-SMOKE' if scope == 'smoke' else '')
        key = identity + '-' + stage_name(index, shot) + '-' + kind
        root = run_root(W, mode, method, scope)
        train = kind == 'train'
        script = 'run_c_stage.py' if train else 'run_c_eval.py'
        command = [python, str(tools / script), '--work-root', str(W), '--method', method,
                   '--instruction-mode', mode, '--stage', str(index), '--scope', scope]
        if not train:
            command += ['--mode', kind]
        if shot:
            command += ['--shot', str(shot)]
        dependencies = []
        if train and scope == 'full':
            dependencies.extend(run_id('single', m) + '-SMOKE-' + stage_name(1) + '-train' for m in METHODS)
            if index > 1 or shot:
                dependencies.append(identity + '-' + stage_name(6 if shot else index - 1) + '-train')
        elif not train:
            dependencies.append(identity + '-' + stage_name(index) + '-train')
        required = []
        if train:
            dataset = 'Places365' if shot else TASKS[index - 1]
            required.append(gate(mode, dataset, True, shot))
            required.extend(gate(mode, name) for name in (('Places365',) if shot else TASKS[:index]))
        else:
            datasets = {'zero-shot': ZERO_SHOT, 'ablation': TASKS,
                        'routing': DATASETS, 'qualitative': ('ScienceQA', 'Flickr30k')}[kind]
            required.extend(gate(mode, name) for name in datasets)
        if method == 'smolora':
            if mode not in embedding_cache:
                try:
                    embedding_cache[mode] = {'ok': True, 'evidence': embedding_gate(W, mode)}
                except (OSError, ValueError, KeyError) as error:
                    embedding_cache[mode] = {'ok': False, 'reason': str(error)}
            required.append(embedding_cache[mode])
        report = root / stage_name(index, shot) / ('stage-report.json' if train else kind + '-report.json')
        completed = report.is_file() and load(report).get('ok') is True
        target = a.output / (key + '.sbatch')
        exports = ('export NCCL_P2P_DISABLE=1\n'
            + 'export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8\n'
            + 'export LD_LIBRARY_PATH='
            + shlex.quote(str(W / 'envs/llava/lib/python3.10/site-packages/torch/lib'))
            + ':\"$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}\"\n')
        text = '#!/bin/bash\n' + '\n'.join(('#SBATCH --account=ys_ms', '#SBATCH --partition=' + a.partition,
            '#SBATCH --qos=base_qos', '#SBATCH --gres=gpu:4', '#SBATCH --cpus-per-task=32',
            '#SBATCH --mem=192G', '#SBATCH --time=0-23:00:00', '#SBATCH --exclude=node05', '#SBATCH --job-name=' + key,
            '#SBATCH --output=' + str(a.output / (key + '-%j.log')))) + '\nset -euo pipefail\n' + exports + shlex.join(command) + '\n'
        with target.open('x') as stream:
            stream.write(text)
        jobs.append({'id': key, 'scope': scope, 'method': method, 'instruction_mode': mode,
            'stage': index, 'shot': shot, 'kind': kind, 'dependencies': dependencies,
            'command': command, 'sbatch': str(target), 'required_assets': required,
            'asset_ready': all(item['ok'] for item in required), 'completed': completed,
            'report': str(report), 'completed_evidence': evidence(report) if completed else None})

    for method in METHODS:
        add('single', method, 1, 'train', 'smoke')
    for mode in MODES:
        for method in METHODS:
            for index in range(1, 7):
                add(mode, method, index, 'train')
            for shot in (5, 10):
                add(mode, method, 6, 'train', shot=shot)
            add(mode, method, 6, 'zero-shot')
            for index in (1, 6):
                add(mode, method, index, 'qualitative')
    for kind in ('ablation', 'routing'):
        add('single', 'ours', 6, kind)
    manifest = {'schema_version': 1, 'protocol': 'C', 'scope': 'configuration', 'jobs': jobs,
        'execution_complete': False, 'collector_command': [python, str(tools / 'collect_smolora.py'),
            '--work-root', str(W), '--output', str(W / 'c/summary-C.json')]}
    if a.submit:
        if a.submit == 'full':
            require(all(job['completed'] for job in jobs if job['scope'] == 'smoke'),
                    'run actual C method smokes first; preparation is not a smoke gate')
        states = {}
        for job in jobs:
            if job['completed']:
                states[job['id']] = 'complete'
                continue
            if job['scope'] != a.submit or not job['asset_ready']:
                job['submission'] = 'held: scope/assets'
                continue
            if any(dep not in states for dep in job['dependencies']):
                job['submission'] = 'held: unmet dependency'
                continue
            dependency_ids = [states[dep] for dep in job['dependencies'] if states[dep] != 'complete']
            command = ['sbatch', '--parsable', '--kill-on-invalid-dep=yes']
            if dependency_ids:
                command += ['--dependency=afterok:' + ':'.join(dependency_ids)]
            command.append(job['sbatch'])
            result = subprocess.run(command, text=True, capture_output=True, check=True)
            job_id = result.stdout.strip().split(';')[0]
            receipt = {'job_id': job_id, 'argv': command, 'stdout': result.stdout, 'stderr': result.stderr}
            with (a.output / 'submissions.jsonl').open('a') as stream:
                stream.write(json.dumps(receipt) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            require(job_id.isdecimal(), 'sbatch returned an invalid job ID')
            states[job['id']] = job_id
            job['submission'] = receipt
    dump(a.output / 'campaign-C.json', manifest)


if __name__ == '__main__':
    main()
