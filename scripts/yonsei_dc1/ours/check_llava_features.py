#!/usr/bin/env python3
"""Diagnostic only: real frozen7B router features for images and valid ScienceQA None."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def tensor_digest(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('real7B feature smoke requires a SLURM GPU allocation')
    import torch
    from PIL import Image
    from llava.mm_utils import process_images
    from ours_llava.model import attach_ours_llava, load_base_llava, router_features
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    W = args.work_root.resolve()
    prepared = json.loads((W / 'assets-llava.json').read_text())
    if prepared.get('ok') is not True:
        raise ValueError('shared assets did not pass')
    models = {name: Path(prepared['models'][name]['path']) for name in ('vicuna', 'clip', 'projector')}
    metadata = {'model_name_or_path': str(models['vicuna']), 'vision_tower': str(models['clip']),
                'pretrain_mm_mlp_adapter': str(models['projector'] / 'mm_projector.bin'),
                'version': 'v1', 'model_max_length': 2048, 'padding_side': 'right',
                'mm_projector_type': 'mlp2x_gelu', 'mm_vision_select_layer': -2,
                'mm_vision_select_feature': 'patch', 'mm_use_im_start_end': False,
                'mm_use_im_patch_token': False, 'torch_dtype': 'bfloat16',
                'missing_image_policy': 'native_zero_pixels', 'image_aspect_ratio': 'pad'}
    report = {'ok': False, 'diagnostic_only': True, 'production_features_verified': False,
              'production_router_verified': False, 'started_at': time.time(),
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'metadata': metadata,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    try:
        tokenizer, model, processor, _ = load_base_llava(metadata, device=torch.device('cuda', 0), dtype=torch.bfloat16)
        bank = attach_ours_llava(model)
        bank.add_expert()
        model.train()
        if model.training or any(module.training for module in model.modules()):
            raise RuntimeError('frozen production model entered train mode')
        image_row = json.loads((W / 'data/cl4vqa/train/train_q_recognition.json').read_text())[0]
        science = json.loads((W / 'data/smolora/Instructions_Single/ScienceQA/train.json').read_text())
        no_image = next(row for row in science if 'image' not in row)
        human = next(turn['value'] for turn in no_image['conversations'] if turn['from'] == 'human')
        image_human = next(turn['value'] for turn in image_row['conversations'] if turn['from'] == 'human')
        with Image.open(W / 'data/llava' / image_row['image']) as source:
            image = process_images([source.convert('RGB')], processor, model.config)[0]
        real = router_features(model, bank, tokenizer, image, image_human)
        missing = router_features(model, bank, tokenizer, None, human)
        crop = processor.crop_size
        zero = torch.zeros(3, crop['height'], crop['width'])
        explicit_zero = router_features(model, bank, tokenizer, zero, human)
        for value in (real, missing, explicit_zero):
            if tuple(value.shape) != (5120,) or value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                raise RuntimeError('real7B feature dimension/dtype/finiteness contract failed')
            norms = torch.stack((value[:1024].norm(), value[1024:].norm()))
            if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5):
                raise RuntimeError('image/text feature blocks are not unit normalized')
        if not torch.equal(missing, explicit_zero):
            raise RuntimeError('valid None policy differs from native zero-pixels features')
        if bank.active != 0 or bank.mode != 'single' or model.training:
            raise RuntimeError('feature extraction did not restore bank/model state')
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError('frozen feature extraction produced gradients')
        report.update(ok=True, production_features_verified=True, zero_pixels_exact=True,
                      feature_dim=5120, modality_dims=[1024, 4096], target_count=len(bank.projections),
                      image_feature_sha256=tensor_digest(real), imageless_feature_sha256=tensor_digest(missing),
                      image_train_row_id=image_row.get('id'), imageless_train_row_id=no_image.get('id'),
                      gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()))
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as destination:
            json.dump(report, destination, indent=2)
            destination.write('\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
