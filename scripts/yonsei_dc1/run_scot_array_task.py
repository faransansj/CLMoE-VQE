#!/usr/bin/env python3
"""Run one manifest-bound full experiment or verifier inside a Slurm array."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def commands(mode, manifest, array_id, task_id):
    rows = manifest['jobs' if mode == 'train' else 'verdicts']
    row = rows[int(task_id)]
    identity = f'{array_id}_{task_id}'
    if row['job_id'] != identity:
        raise ValueError('Array task identity differs from frozen manifest')
    root = manifest['root']
    python = f'{root}/venv-native/bin/python'
    if mode == 'verify':
        return [[python, '-B', f'{root}/remaining-tools-20261104-v6/summarize_scot_protocol_runs.py',
                 '--output', row['path'], '--runs', *[run['run'] for run in row['runs']]]]
    if row['scope'] != 'full' or row['variant'] not in ('public', 'paper'):
        raise ValueError('Only full public/paper experiments are supported')
    args = ['--variant', row['variant'], '--scope', 'full', '--experiment', row['experiment'],
            '--protocol', row['protocol']]
    if row['protocol'] == 'vqav2-composition' and row['fold'] in ('G1', 'G2', 'G3', 'G4', 'G5'):
        args += ['--fold', row['fold']]
    elif row['protocol'] != 'vqav2-standard' or row['fold'] is not None:
        raise ValueError('Invalid VQAv2 protocol/fold')
    expected = f"{root}/runs/vqav2-ablation-{row['experiment']}-full-{identity}-{row['variant']}-{row['fold'] or 'standard'}"
    if row['run'] != expected:
        raise ValueError('Run directory differs from array identity')
    prefix = [python, '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
              '--nproc_per_node=1', '--']
    tools = f'{root}/remaining-tools-20261104-v3'
    return [prefix + [f'{tools}/run_scot_protocol.py', '--readiness',
                      f'{root}/remaining-vqav2-2684550/readiness.json', *args, '--output', row['run']],
            prefix + [f'{tools}/reload_scot_protocol.py', '--run', row['run'],
                      '--output', row['run'] + '-reload']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'verify'))
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    planned = commands(args.mode, manifest, os.environ['SLURM_ARRAY_JOB_ID'],
                       os.environ['SLURM_ARRAY_TASK_ID'])
    env = dict(os.environ, OMP_NUM_THREADS='4' if args.mode == 'train' else '1',
               MKL_NUM_THREADS='4' if args.mode == 'train' else '1', PYTHONDONTWRITEBYTECODE='1')
    if args.mode == 'train':
        for name in ('PYTHONPATH', 'PYTHONHOME', 'LD_PRELOAD'):
            env.pop(name, None)
    for command in planned:
        subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
