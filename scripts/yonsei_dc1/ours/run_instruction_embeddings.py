#!/usr/bin/env python3
"""Run the native canonical/variant-mean instruction producer on allocated CPUs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import runpy
import sys
import time
import traceback


MINILM_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--mode', choices=('single', 'multi'), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('native model execution requires an allocated CPU job')
    work = args.work_root.resolve()
    source = work / 'src/smolora/scripts/SMoLoRA' / ('ins_gen.py' if args.mode == 'single' else 'ins_gen_multi.py')
    model = work / 'hf_cache/all-MiniLM-L6-v2'
    output = work / 'c/playground' / ('ins_emb_' + args.mode + '.pkl')
    receipt = output.with_suffix('.provenance.json')
    if output.exists() or receipt.exists():
        raise FileExistsError('refusing to overwrite native embeddings or a prior attempt')
    output.parent.mkdir(parents=True, exist_ok=True)
    native_argv = [str(source), '--model_path', str(model)]
    visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
    report = {'ok': False, 'mode': args.mode, 'argv': native_argv,
              'observer_argv': sys.argv.copy(), 'source_sha256': sha256(source),
              'observer_sha256': sha256(Path(__file__)), 'model_revision': MINILM_REVISION,
              'model_files': {str(p.relative_to(model)): sha256(p) for p in sorted(model.rglob('*'))
                              if p.is_file() and not any(part.startswith('.') for part in p.relative_to(model).parts)},
              'started_at': time.time(), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
              'cuda_visible_devices': visibility,
              'environment': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}
    if not report['model_files'] or 'pytorch_model.bin' not in report['model_files']:
        raise FileNotFoundError('the pinned MiniLM snapshot is incomplete')
    for name in report['model_files']:
        metadata = model / '.cache/huggingface/download' / (name + '.metadata')
        if not metadata.is_file() or metadata.read_text().splitlines()[0] != MINILM_REVISION:
            raise ValueError('snapshot revision is not attested for ' + name)
    previous_argv = sys.argv
    try:
        sys.argv = native_argv
        runpy.run_path(str(source), run_name='__main__')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != visibility:
            raise RuntimeError('native producer changed the scheduler CUDA allocation')
        import torch
        with output.open('rb') as handle:
            tensor = pickle.load(handle)
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (7, 384):
            raise ValueError('native instruction tensor must be exactly7x384')
        if tensor.device.type != 'cpu' or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError('native CPU instruction tensor must be finite float32')
        report.update(ok=True, output=str(output), output_sha256=sha256(output),
                      shape=list(tensor.shape), dtype=str(tensor.dtype),
                      policy='native seven canonical instructions' if args.mode == 'single'
                      else 'native five-variant mean for each of seven instructions; no normalization')
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        sys.argv = previous_argv
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - report['started_at']
        with receipt.open('x') as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write('\n')
        print(json.dumps({'ok': report['ok'], 'mode': args.mode, 'receipt': str(receipt)}), flush=True)


if __name__ == '__main__':
    main()
