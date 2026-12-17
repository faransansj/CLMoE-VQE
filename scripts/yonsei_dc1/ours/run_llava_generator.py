#!/usr/bin/env python3
"""Run an official generator on one torchrun rank without changing GPU visibility."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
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
    parser.add_argument('--generator', required=True)
    parser.add_argument('--answers-dir', type=Path, required=True)
    parser.add_argument('--ours-bank', type=Path)
    parser.add_argument('--variant', choices=('native', 'oracle', 'image', 'question', 'random', 'uniform'), default='native')
    parser.add_argument('--oracle-task-index', type=int)
    options, native = parser.parse_known_args()
    if native[:1] == ['--']:
        native = native[1:]
    for flag in ('--answers-file', '--num-chunks', '--chunk-idx'):
        if flag in native:
            raise ValueError('rank-bound wrapper owns ' + flag)
    question_path = Path(native[native.index('--question-file') + 1])
    questions = json.loads(question_path.read_text())
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    chunk_size = math.ceil(len(questions) / world)
    selected = questions[rank * chunk_size:(rank + 1) * chunk_size]
    if not selected:
        raise ValueError('native chunking gives this rank no questions')
    options.answers_dir.mkdir(parents=True, exist_ok=True)
    answer_path = options.answers_dir / f'{world}_{rank}.jsonl'
    if answer_path.exists():
        raise FileExistsError(answer_path)
    native += ['--answers-file', str(answer_path), '--num-chunks', str(world), '--chunk-idx', str(rank)]
    import torch
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError('rank has no assigned CUDA device')
    torch.cuda.set_device(local_rank)
    visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
    started = time.time()
    report = {'ok': False, 'generator': options.generator, 'native_argv': native,
              'rank': rank, 'local_rank': local_rank, 'world_size': world,
              'cuda_visible_devices': visibility, 'started_at': started,
              'variant': options.variant, 'ours_bank': str(options.ours_bank) if options.ours_bank else None,
              'question_file_sha256': sha256(question_path), 'generation_calls': 0,
              'generation_seconds': 0.0, 'observer_sha256': sha256(__file__),
              'gpu': torch.cuda.get_device_name(local_rank)}
    original_argv = sys.argv
    original_builder = None
    builder = None
    try:
        if options.ours_bank:
            arguments = ['--generator', options.generator, '--ours_bank', str(options.ours_bank),
                         '--variant', options.variant]
            if options.variant == 'random':
                arguments += ['--ours_random_seed', str(42 + rank)]
            if options.oracle_task_index is not None:
                arguments += ['--oracle_task_index', str(options.oracle_task_index)]
            sys.argv = ['ours_llava.eval_entry', *arguments, *native]
            runpy.run_module('ours_llava.eval_entry', run_name='__main__')
        else:
            if options.variant != 'native' or options.oracle_task_index is not None:
                raise ValueError('routing interventions apply only to ours')
            import llava.model.builder as builder
            original_builder = builder.load_pretrained_model
            torch.cuda.reset_peak_memory_stats(local_rank)

            def load_model(*args, **kwargs):
                if os.environ.get('CUDA_VISIBLE_DEVICES') != visibility:
                    raise RuntimeError('native generator changed the SLURM CUDA allocation')
                kwargs['device'] = f'cuda:{local_rank}'
                kwargs['device_map'] = {'': local_rank}
                tokenizer, model, processor, context = original_builder(*args, **kwargs)
                model.eval()
                report['model_parameters'] = sum(p.numel() for p in model.parameters())
                report['adapter_parameters'] = sum(p.numel() for name, p in model.named_parameters() if 'lora_' in name)
                generate = model.generate

                def observe_generate(*positional, **keywords):
                    torch.cuda.synchronize(local_rank)
                    begin = time.perf_counter()
                    result = generate(*positional, **keywords)
                    torch.cuda.synchronize(local_rank)
                    report['generation_calls'] += 1
                    report['generation_seconds'] += time.perf_counter() - begin
                    return result

                model.generate = observe_generate
                return tokenizer, model, processor, context

            builder.load_pretrained_model = load_model
            sys.argv = [options.generator, *native]
            runpy.run_module(options.generator, run_name='__main__')
        answers = [json.loads(line) for line in answer_path.read_text().splitlines()]
        if [row['question_id'] for row in answers] != [row['question_id'] for row in selected]:
            raise RuntimeError('native output does not cover the exact ordered question chunk')
        if not all(isinstance(row['text'], str) for row in answers):
            raise TypeError('native generator returned a non-string answer')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != visibility:
            raise RuntimeError('generator changed the SLURM CUDA allocation')
        report['answer_count'] = len(answers)
        report['answers_sha256'] = sha256(answer_path)
        if not options.ours_bank and report['generation_calls'] != len(selected):
            raise RuntimeError('native generator did not generate exactly once per question')
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        sys.argv = original_argv
        if original_builder is not None:
            builder.load_pretrained_model = original_builder
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - started
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(local_rank)
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(local_rank)
        with answer_path.with_suffix('.execution.json').open('x') as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write('\n')
        print(json.dumps({'ok': report['ok'], 'rank': rank, 'answers': str(answer_path)}), flush=True)


if __name__ == '__main__':
    main()
