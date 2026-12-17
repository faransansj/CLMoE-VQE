#!/usr/bin/env python3
"""Observe the unchanged native LLaVA training method under torchrun.

External torchrun supplies rank/device binding; the native HF DeepSpeed config
still owns baseline optimization. DeepSpeed's GPU-selecting launcher is not run.
"""
import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('clmoe', 'vanilla', 'smolora', 'seqlora'), required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--scope', choices=('smoke', 'full'), required=True)
    parser.add_argument('--expected-world-size', type=int, required=True)
    options, native_argv = parser.parse_known_args()
    if native_argv[:1] == ['--']:
        native_argv = native_argv[1:]

    def value(flag):
        return native_argv[native_argv.index(flag) + 1]

    output = Path(value('--output_dir'))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('refusing to reuse a native stage output: ' + str(output))
    assets = json.loads(options.assets.read_text())
    if assets.get('ok') is not True:
        raise ValueError('shared immutable asset preparation did not pass')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world != options.expected_world_size:
        raise ValueError(f'expected {options.expected_world_size} ranks, got {world}')
    if ('--max_steps' in native_argv) != (options.scope == 'smoke'):
        raise ValueError('only explicitly diagnostic smoke may limit native steps')
    if options.scope == 'smoke' and value('--max_steps') != '20':
        raise ValueError('approved B/C smoke is exactly20 optimizer steps')
    if '--deepspeed' not in native_argv:
        raise ValueError('native baselines require their approved DeepSpeed config')

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        raise RuntimeError('the SLURM allocation does not expose the required GPUs')
    torch.cuda.set_device(local_rank)
    torch.cuda.reset_peak_memory_stats(local_rank)
    visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
    from llava.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
    replace_llama_attn_with_flash_attn()
    module = {'clmoe': 'train_MOE', 'vanilla': 'train',
              'smolora': 'train_SMoLoRA', 'seqlora': 'train'}[options.method]
    native = importlib.import_module('llava.train.' + module)
    expected = options.native_root.resolve() / 'llava/train' / (module + '.py')
    if Path(native.__file__).resolve() != expected:
        raise RuntimeError('PYTHONPATH selected the wrong native source tree')
    started = time.time()
    report = {'ok': False, 'scope': options.scope, 'diagnostic_only': options.scope == 'smoke',
              'method': options.method, 'native_argv': native_argv, 'rank': rank,
              'local_rank': local_rank, 'world_size': world, 'started_at': started,
              'launcher': 'torchrun; native HF DeepSpeed configuration preserved',
              'cuda_visible_devices': visibility, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'nccl_p2p_disable': os.environ.get('NCCL_P2P_DISABLE'),
              'gpu': torch.cuda.get_device_name(local_rank), 'torch': torch.__version__,
              'cuda_runtime': torch.version.cuda, 'assets_sha256': sha256(options.assets),
              'training_json': {'path': value('--data_path'), 'sha256': sha256(value('--data_path'))},
              'deepspeed_config': {'path': value('--deepspeed'), 'sha256': sha256(value('--deepspeed'))},
              'source_hashes': {str(p): sha256(p) for p in sorted(options.native_root.rglob('*.py'))},
              'observer_sha256': sha256(__file__), 'microsteps': 0,
              'training_step_seconds': 0.0, 'loss_min': None, 'loss_max': None}
    observed = []
    original = native.LLaVATrainer

    class ObservedTrainer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observed.append(self)
            report['training_arguments'] = self.args.to_dict()
            report['dataset_rows'] = len(self.train_dataset)
            report['trainable_parameters'] = {
                name: {'shape': list(getattr(p, 'ds_shape', p.shape)),
                       'numel': int(getattr(p, 'ds_numel', p.numel()))}
                for name, p in self.model.named_parameters() if p.requires_grad}
            report['trainable_parameter_count'] = sum(p['numel'] for p in report['trainable_parameters'].values())

        def compute_loss(self, model, inputs, return_outputs=False):
            result = super().compute_loss(model, inputs, return_outputs=return_outputs)
            loss = result[0] if return_outputs else result
            scalar = loss.detach().float().item()
            if not math.isfinite(scalar):
                raise FloatingPointError(f'non-finite native loss at optimizer step{self.state.global_step}')
            report['loss_min'] = scalar if report['loss_min'] is None else min(report['loss_min'], scalar)
            report['loss_max'] = scalar if report['loss_max'] is None else max(report['loss_max'], scalar)
            return result

        def training_step(self, model, inputs):
            torch.cuda.synchronize(local_rank)
            begin = time.perf_counter()
            result = super().training_step(model, inputs)
            torch.cuda.synchronize(local_rank)
            report['training_step_seconds'] += time.perf_counter() - begin
            report['microsteps'] += 1
            return result

    native.LLaVATrainer = ObservedTrainer
    original_argv = sys.argv
    sys.argv = [native.__file__, *native_argv]
    try:
        native.train()
        if len(observed) != 1 or report['microsteps'] < 1:
            raise RuntimeError('native entrypoint did not run the observed trainer')
        trainer = observed[0]
        report['trainer_state'] = dataclasses.asdict(trainer.state)
        report['optimizer_class'] = type(trainer.optimizer).__module__ + '.' + type(trainer.optimizer).__qualname__
        report['scheduler_class'] = type(trainer.lr_scheduler).__module__ + '.' + type(trainer.lr_scheduler).__qualname__
        engine_scheduler = getattr(trainer.model_wrapped, 'lr_scheduler', None)
        report['engine_scheduler_class'] = (type(engine_scheduler).__module__ + '.' + type(engine_scheduler).__qualname__)
        if options.scope == 'smoke' and trainer.state.global_step != 20:
            raise RuntimeError('native smoke did not complete20 optimizer steps')
        if options.scope == 'full' and (trainer.state.epoch is None or trainer.state.epoch < 1):
            raise RuntimeError('native full run did not complete its one-epoch budget')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != visibility:
            raise RuntimeError('native training changed the SLURM CUDA allocation')
        if rank == 0:
            required = ('adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin')
            report['checkpoints'] = {name: {'bytes': (output / name).stat().st_size,
                                           'sha256': sha256(output / name)} for name in required}
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        sys.argv = original_argv
        native.LLaVATrainer = original
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - started
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(local_rank)
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(local_rank)
        report['environment'] = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
        output.mkdir(parents=True, exist_ok=True)
        with (output / f'native_provenance.rank{rank}.json').open('x') as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write('\n')
        print(json.dumps({'ok': report['ok'], 'rank': rank, 'output': str(output)}), flush=True)


if __name__ == '__main__':
    main()
