#!/usr/bin/env python3
"""Replay a captured failed forward; no optimizer, training result or protocol change."""
import argparse
import json
import os
from pathlib import Path
import sys

from diagnose_scot_predictions import sha256

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run only inside a SLURM allocation')
    provenance = json.loads((args.run / 'provenance.json').read_text())
    snapshot = args.run / 'nonfinite-forward.pt'
    if sha256(snapshot) != provenance['nonfinite_forward']['sha256']:
        raise RuntimeError('Failure snapshot hash mismatch')
    code = Path(provenance['code'])
    for name, digest in provenance['source_files_sha256'].items():
        if sha256(code / name) != digest:
            raise RuntimeError(f'Native source changed: {name}')
    sys.path[:0] = [str(code), str(code / 'VL-T5/src')]
    import torch
    from transformers import T5Config
    from vqa_model import VLT5VQA
    if torch.__version__ != '2.2.2+cu121' or torch.cuda.device_count() != 1:
        raise RuntimeError('Require pinned runtime and one SLURM GPU')
    data = torch.load(snapshot, map_location='cpu')
    report = {'kind': 'SCoT-failed-forward-diagnostic', 'training_result': False,
              'source_run': str(args.run), 'completed_finite_calls': data['completed_finite_calls'],
              'captured_loss_key': data['loss_key'], 'captured_loss': str(data['loss'].item()),
              'captured_autocast': data['autocast_enabled'], 'captured_dtype': data['autocast_dtype'],
              'nonfinite_parameters': [name for name, value in data['model'].items()
                  if value.is_floating_point() and not torch.isfinite(value).all().item()],
              'variants': {}}
    model = VLT5VQA(T5Config.from_dict(data['config'])).cuda()
    model.load_state_dict(data['model'], strict=True)
    model.train(data['training'])

    def tensors(value):
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)

    for label, dtype in [('fp16', torch.float16), ('fp32', None), ('bf16', torch.bfloat16)]:
        findings = []
        handles = []

        def hook(name):
            def inspect(module, inputs, output):
                for value in tensors(output):
                    if not value.is_floating_point():
                        continue
                    finite = torch.isfinite(value)
                    if not finite.all().item() and len(findings) < 24:
                        findings.append({'module': name, 'type': type(module).__name__,
                            'shape': list(value.shape), 'dtype': str(value.dtype),
                            'nan': torch.isnan(value).sum().item(),
                            'inf': torch.isinf(value).sum().item(),
                            'finite_absmax': torch.where(finite, value.abs(), 0).max().item()})
            return inspect

        for name, module in model.named_modules():
            handles.append(module.register_forward_hook(hook(name)))
        torch.set_rng_state(data['rng_before_forward']['cpu'])
        torch.cuda.set_rng_state(data['rng_before_forward']['cuda'])
        try:
            with torch.no_grad(), torch.autocast('cuda', dtype=dtype or torch.float16, enabled=dtype is not None):
                result = model.train_step(*data['args'], **data['kwargs'])
            report['variants'][label] = {'losses': {
                key: {'value': str(value.item()), 'finite': bool(torch.isfinite(value).all().item())}
                for key, value in result.items() if key.startswith('loss') and torch.is_tensor(value)},
                'nonfinite_module_outputs': findings}
            del result
        finally:
            for handle in handles:
                handle.remove()
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
