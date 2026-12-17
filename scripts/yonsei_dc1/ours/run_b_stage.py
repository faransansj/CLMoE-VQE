#!/usr/bin/env python3
"""Execute one approved CL4VQA stage, including native postprocessing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import uuid

from run_native_llava_train import sha256

TASKS = ('recognition', 'location', 'judge', 'commonsense', 'count',
         'action', 'color', 'type', 'subcategory', 'causal')


def b_torchrun(python):
    # Torch 2.0.1's --standalone selects a fixed port on collocated jobs.
    return [python, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=2',
            '--rdzv-backend=c10d', '--rdzv-endpoint=localhost:0', f'--rdzv-id={uuid.uuid4().hex}']


def checkpoint(root, task, method, raw=False):
    directory = root / 'checkpoints'
    if raw:
        directory /= 'Only_Pretrain_1.5_MOE_2'
    return directory / task / ('llava-1.5-7b-ours' if method == 'ours' else 'llava-1.5-7b-lora')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--method', choices=('clmoe', 'vanilla', 'ours'), required=True)
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--stage', type=int, choices=range(1, 11), required=True)
    parser.add_argument('--scope', choices=('smoke', 'full'), required=True)
    args = parser.parse_args()
    if args.method == 'vanilla' and args.direction != 'forward':
        raise ValueError('the approved B campaign has forward Vanilla only')
    if args.scope == 'smoke' and (args.stage != 1 or args.direction != 'forward'):
        raise ValueError('the approved B smoke uses the first forward task')
    if int(os.environ.get('SLURM_GPUS_ON_NODE', '0')) != 2:
        raise RuntimeError('B requires a SLURM two-GPU allocation')
    tasks = TASKS if args.direction == 'forward' else tuple(reversed(TASKS))
    task = tasks[args.stage - 1]
    root = args.run_root.resolve()
    stage_root = root / f'stage-{args.stage:02d}-{task}'
    stage_root.mkdir(parents=True, exist_ok=False)
    report_path = stage_root / 'stage-report.json'
    started = time.time()
    report = {'ok': False, 'protocol': 'B', 'method': args.method,
              'direction': args.direction, 'stage': args.stage, 'task': task,
              'scope': args.scope, 'diagnostic_only': args.scope == 'smoke',
              'started_at': started, 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    W = args.work_root.resolve()
    native = W / 'src/clmoe'
    tools = W / 'repo/scripts/yonsei_dc1/ours'
    models = Path('/scratch2/faransansj/CLMoE-VQE/models')
    assets = W / 'assets-llava.json'
    prepared = json.loads(assets.read_text())
    if prepared.get('ok') is not True:
        raise ValueError('shared LLaVA assets are not certified')
    model_paths = {name: Path(prepared['models'][name]['path']) for name in ('vicuna', 'clip', 'projector')}
    if any(model_paths[name] != models / name for name in model_paths):
        raise ValueError('immutable B model locations differ from approved assets')
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(native) + ':' + str(W / 'repo'),
                       HF_HOME=str(W / 'hf_cache'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', MAX_JOBS='16',
                       CUDA_HOME='/opt/ohpc/pub/apps/cuda/11.8',
                       TORCH_EXTENSIONS_DIR=str(W / 'torch-extensions'), PYTHONDONTWRITEBYTECODE='1',
                       TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')
    environment['PATH'] = str(W / 'envs/llava/bin') + ':' + environment['CUDA_HOME'] + '/bin:' + environment['PATH']
    environment['LD_LIBRARY_PATH'] = (str(W / 'envs/llava/lib/python3.10/site-packages/torch/lib')
                                      + ':' + environment['CUDA_HOME'] + '/lib64:'
                                      + environment.get('LD_LIBRARY_PATH', ''))
    runtime = root / 'runtime'
    runtime.mkdir(exist_ok=True)
    environment['CLMOE_TASK_FILE'] = str(runtime / 'task.txt')
    environment['CLMOE_CHECKPOINT_ROOT'] = str(root / 'checkpoints')
    raw = args.method == 'clmoe' and args.stage > 1
    output = checkpoint(root, task, args.method, raw=raw)
    previous = checkpoint(root, tasks[args.stage - 2], args.method) if args.stage > 1 else None
    python = str(W / 'envs/llava/bin/python')
    common = ['--model_name_or_path', str(models / 'vicuna'), '--version', 'v1',
              '--data_path', str(W / 'data/cl4vqa/train' / f'train_q_{task}.json'),
              '--image_folder', str(W / 'data/llava'), '--vision_tower', str(models / 'clip'),
              '--mm_projector_type', 'mlp2x_gelu', '--mm_vision_select_layer', '-2',
              '--mm_use_im_start_end', 'False', '--mm_use_im_patch_token', 'False',
              '--image_aspect_ratio', 'pad', '--group_by_modality_length', 'True', '--bf16', 'True',
              '--output_dir', str(output), '--num_train_epochs', '1', '--per_device_train_batch_size', '8',
              '--per_device_eval_batch_size', '8', '--gradient_accumulation_steps', '1',
              '--evaluation_strategy', 'no', '--save_strategy', 'steps', '--save_steps', '50000',
              '--save_total_limit', '1', '--learning_rate', '2e-4', '--weight_decay', '0.',
              '--warmup_ratio', '0.03', '--lr_scheduler_type', 'cosine', '--logging_steps', '1',
              '--tf32', 'True', '--model_max_length', '2048', '--gradient_checkpointing', 'True',
              '--dataloader_num_workers', '4', '--lazy_preprocess', 'True', '--report_to', 'none', '--task', task]
    if args.scope == 'smoke':
        common += ['--max_steps', '20']
    launch = b_torchrun(python)
    if args.method == 'ours':
        launch += ['--module', 'ours_llava.train_ours']
        common += ['--pretrain_mm_mlp_adapter', str(models / 'projector/mm_projector.bin'),
                   '--freeze_backbone', 'True', '--freeze_mm_mlp_adapter', 'True',
                   '--ours_task_name', task, '--ours_router_memory', '500']
        if previous:
            common += ['--ours_bank_in', str(previous / 'ours_bank.pth')]
    else:
        launch += [str(tools / 'run_native_llava_train.py'), '--method', args.method,
                   '--native-root', str(native), '--assets', str(assets), '--scope', args.scope,
                   '--expected-world-size', '2', '--']
        common += ['--deepspeed', str(native / 'scripts/zero3_offload.json'), '--lora_enable', 'True',
                   '--lora_r', '64', '--lora_alpha', '128', '--mm_projector_lr', '2e-5']
        if args.method == 'clmoe':
            common += ['--expert_num', '8']
        if previous:
            common += ['--previous_task_model_path', str(previous)]
        else:
            common += ['--pretrain_mm_mlp_adapter', str(models / 'projector/mm_projector.bin')]
    report['command'] = launch + common
    report['checkpoint'] = str(checkpoint(root, task, args.method))
    report['raw_checkpoint'] = str(output)
    try:
        if previous:
            previous_report = root / f'stage-{args.stage - 1:02d}-{tasks[args.stage - 2]}' / 'stage-report.json'
            if json.loads(previous_report.read_text()).get('ok') is not True:
                raise RuntimeError('previous stage did not pass')
        subprocess.run(launch + common, cwd=native, env=environment, check=True)
        if args.method == 'ours':
            provenance = json.loads((output / 'provenance.json').read_text())
            if provenance.get('ok') is not True:
                raise RuntimeError('ours native-preserving training did not pass')
            if not (output / 'ours_bank.pth').is_file():
                raise FileNotFoundError(output / 'ours_bank.pth')
        else:
            for rank in range(2):
                provenance = json.loads((output / f'native_provenance.rank{rank}.json').read_text())
                if provenance.get('ok') is not True or provenance.get('world_size') != 2:
                    raise RuntimeError('native training rank did not pass')
        if args.method == 'clmoe' and args.scope == 'full':
            subprocess.run([python, str(native / 'statistic.py'), '--task', task], cwd=native, env=environment, check=True)
            if previous:
                merged = checkpoint(root, task, args.method)
                if merged.parent.exists():
                    raise FileExistsError('refusing native merge deletion of ' + str(merged.parent))
                subprocess.run([python, str(native / 'params.py'), '--task1', tasks[args.stage - 2], '--task2', task],
                               cwd=native, env=environment, check=True)
                if args.stage == 2:
                    subprocess.run([python, str(tools / 'inspect_clmoe_momentum.py'), '--raw', str(output),
                                    '--merged', str(merged), '--output', str(stage_root / 'momentum.json')],
                                   cwd=native, env=environment, check=True)
        final_checkpoint = checkpoint(root, task, args.method)
        filenames = ('ours_bank.pth', 'config.json') if args.method == 'ours' else (
            'adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin')
        report['checkpoint_sha256'] = {name: sha256(final_checkpoint / name) for name in filenames}
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - started
        with report_path.open('x') as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write('\n')
        print(json.dumps({'ok': report['ok'], 'report': str(report_path)}), flush=True)


if __name__ == '__main__':
    main()
