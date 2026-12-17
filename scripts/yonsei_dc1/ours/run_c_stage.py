#!/usr/bin/env python3
"""Train and freshly evaluate one C stage or independent Places branch.

--work-root W --method ours|smolora|seqlora --instruction-mode single|multi
--stage 1..6 --scope smoke|full [--shot 5|10]. Outputs live under
W/c/{runs,smokes}/C-{SINGLE,MULTI}-{METHOD}/stage-* or branch-fs*.
Every successful full stage includes complete seen-task evaluation. All methods
repeat smoke/final-stage/Places answers in a second independent process.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time
import traceback

from c_protocol import (METHODS, MODES, TASKS, allocation, annotation, assets_gate,
    checkpoint, dump, embedding_gate, environment, evidence, load, models,
    require, run_root, stage_name, SOURCE_PIN)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--instruction-mode', choices=MODES, required=True)
    p.add_argument('--stage', type=int, choices=range(1, 7), required=True)
    p.add_argument('--scope', choices=('smoke', 'full'), required=True)
    p.add_argument('--shot', type=int, choices=(5, 10))
    a = p.parse_args()
    allocation()
    require(not a.shot or (a.stage == 6 and a.scope == 'full'), 'Places branches require full final VQAv2')
    require(a.scope != 'smoke' or (a.stage == 1 and not a.shot), 'C smoke is first task only')
    W = a.work_root.resolve()
    root = run_root(W, a.instruction_mode, a.method, a.scope)
    if a.scope == 'full':
        for method in METHODS:
            gate = load(run_root(W, 'single', method, 'smoke') / stage_name(1) / 'stage-report.json')
            require(gate.get('ok') is True and gate.get('scope') == 'smoke'
                    and gate.get('method') == method and gate.get('diagnostic_only') is True,
                    'all three actual C-method smokes must pass before full training')
    task = 'Places365' if a.shot else TASKS[a.stage - 1]
    coverage = assets_gate(W, a.instruction_mode, task, train=True, shot=a.shot)
    # Gate evaluation assets before spending a training job, but never gate future tasks.
    for name in (('Places365',) if a.shot else TASKS[:a.stage]):
        assets_gate(W, a.instruction_mode, name)
    embedding = embedding_gate(W, a.instruction_mode) if a.method == 'smolora' else None
    previous_stage = 6 if a.shot else a.stage - 1
    previous = checkpoint(root, previous_stage, a.method) if previous_stage else None
    previous_report = None
    if previous:
        previous_report = root / stage_name(previous_stage) / 'stage-report.json'
        require(load(previous_report).get('ok') is True, 'previous stage training/evaluation gate failed')
    stage = root / stage_name(a.stage, a.shot)
    stage.mkdir(parents=True, exist_ok=False)
    output = checkpoint(root, a.stage, a.method, a.shot)
    native = W / 'src/smolora'
    tools = W / 'repo/scripts/yonsei_dc1/ours'
    python = str(W / 'envs/llava/bin/python')
    m = models(W)
    micro, accum = (8, 2) if not a.shot and a.stage <= 4 else (4, 4)
    common = ['--model_name_or_path', str(m['vicuna']), '--version', 'v1',
        '--pretrain_mm_mlp_adapter', str(m['projector'] / 'mm_projector.bin'),
        '--data_path', str(annotation(W, a.instruction_mode, task, True, a.shot)),
        '--image_folder', str(W / 'data/llava'), '--vision_tower', str(m['clip']),
        '--mm_projector_type', 'mlp2x_gelu', '--mm_vision_select_layer', '-2',
        '--mm_use_im_start_end', 'False', '--mm_use_im_patch_token', 'False',
        '--image_aspect_ratio', 'pad', '--group_by_modality_length', 'True', '--bf16', 'True',
        '--output_dir', str(output), '--num_train_epochs', '1',
        '--per_device_train_batch_size', str(micro), '--per_device_eval_batch_size', '16',
        '--gradient_accumulation_steps', str(accum), '--evaluation_strategy', 'no',
        '--save_strategy', 'steps', '--save_steps', '50000', '--save_total_limit', '1',
        '--learning_rate', '1e-4', '--weight_decay', '0.01', '--warmup_ratio', '0.03',
        '--lr_scheduler_type', 'cosine', '--logging_steps', '1', '--tf32', 'True',
        '--model_max_length', '2048', '--gradient_checkpointing', 'True',
        '--dataloader_num_workers', '4', '--lazy_preprocess', 'True', '--report_to', 'none', '--seed', '42']
    if a.scope == 'smoke':
        common += ['--max_steps', '20']
    launch = [python, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=4']
    if a.method == 'ours':
        launch += ['--module', 'ours_llava.train_ours']
        common += ['--freeze_backbone', 'True', '--freeze_mm_mlp_adapter', 'True',
                   '--ours_task_name', task, '--ours_router_memory', '128', '--ours_router_seed', '42']
        if previous:
            common += ['--ours_bank_in', str(previous / 'ours_bank.pth')]
    else:
        launch += [str(tools / 'run_native_llava_train.py'), '--method', a.method,
            '--native-root', str(native), '--assets', str(W / 'assets-llava.json'),
            '--scope', a.scope, '--expected-world-size', '4', '--']
        common += ['--deepspeed', str(native / 'scripts/zero3_offload.json'), '--lora_enable', 'True',
                   '--lora_r', '128', '--lora_alpha', '256', '--mm_projector_lr', '2e-5']
        if a.method == 'smolora':
            common += ['--expert_num', '8', '--ins_type', str(6 if a.shot else a.stage - 1),
                       '--ins_emb', embedding['tensor']['path']]
        if previous:
            common += ['--previous_task_model_path', str(previous)]
    report = {'schema_version': 1, 'protocol': 'C', 'ok': False, 'scope': a.scope,
        'diagnostic_only': a.scope == 'smoke', 'method': a.method, 'instruction_mode': a.instruction_mode,
        'stage': a.stage, 'shot': a.shot, 'task': task, 'started_at': time.time(),
        'source_pin': SOURCE_PIN, 'command': launch + common, 'checkpoint': str(output),
        'assets': coverage, 'embedding': embedding, 'shared_assets': evidence(W / 'assets-llava.json'),
        'execution_patch': evidence(W / 'repo/patches/smolora-ba50e07/0001-execution.patch'),
        'instruction_execution_patch': evidence(W / 'repo/patches/smolora-ba50e07/0002-instruction-embeddings.patch'),
        'previous_stage_report': evidence(previous_report) if previous_report else None,
        'previous_checkpoint_sha256': load(previous_report)['checkpoint_sha256'] if previous_report else None,
        'global_batch': 64, 'seed_basis': 'HF Trainer default 42; paper does not specify seed',
        'slurm_job_id': os.environ['SLURM_JOB_ID']}
    try:
        subprocess.run(launch + common, cwd=native, env=environment(W), check=True)
        if a.method == 'ours':
            paths = [output / 'provenance.json']
            files = ('ours_bank.pth', 'config.json')
            state = load(output / 'trainer_state.json')
        else:
            paths = [output / f'native_provenance.rank{i}.json' for i in range(4)]
            files = ('adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin')
            state = load(paths[0])['trainer_state']
            config = load(output / 'adapter_config.json')
            require(config['r'] == 128 and config['lora_alpha'] == 256, 'native adapter rank/alpha changed')
            targets = {'gate_proj', 'up_proj', 'down_proj'}
            if a.method == 'smolora':
                targets.update(('mm_projector.0', 'mm_projector.2'))
            require(set(config['target_modules']) == targets, 'native target contract changed')
            if a.method == 'smolora':
                require(config['expert_num'] == 8 and config['ins_type'] == (6 if a.shot else a.stage - 1), 'native expert/instruction contract changed')
        records = [load(path) for path in paths]
        require(all(item.get('ok') is True and item['world_size'] == 4 for item in records), 'training rank failed')
        require(state['global_step'] == 20 if a.scope == 'smoke' else state['epoch'] >= 1, 'training budget incomplete')
        lr_trace = [row for row in state['log_history'] if 'learning_rate' in row]
        require(bool(lr_trace), 'actual learning-rate trace is absent')
        report.update(training_provenance=[evidence(path) for path in paths], lr_trace=lr_trace,
            trainer_state=evidence(output / 'trainer_state.json'),
            global_step=state['global_step'], completed_epochs=state['epoch'],
            scheduler_class=records[0].get('scheduler_class'),
            requested_scheduler='cosine', engine_scheduler_class=records[0].get('engine_scheduler_class'),
            checkpoint_sha256={name: evidence(output / name) for name in files}, training_ok=True)
        dump(stage / 'training-report.json', dict(report, ok=True))
        command = [python, str(tools / 'run_c_eval.py'), '--work-root', str(W), '--method', a.method,
            '--instruction-mode', a.instruction_mode, '--stage', str(a.stage), '--scope', a.scope,
            '--mode', 'few-shot' if a.shot else 'seen']
        if a.shot:
            command += ['--shot', str(a.shot)]
        subprocess.run(command, cwd=native, env=environment(W), check=True)
        evaluation = stage / ('few-shot-report.json' if a.shot else 'seen-report.json')
        require(load(evaluation)['ok'] is True, 'stage evaluation/reload failed')
        report.update(evaluation=evidence(evaluation), ok=True)
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - report['started_at']
        dump(stage / 'stage-report.json', report)


if __name__ == '__main__':
    main()
