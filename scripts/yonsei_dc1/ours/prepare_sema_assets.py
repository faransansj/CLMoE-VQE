#!/usr/bin/env python3
"""SEMA assets: CPU resolve -> login download -> CPU prepare (never a smoke gate).

Every phase creates an exclusive report. Failed downloads do not hide other
assets; --only permits a new report for an explicitly retried missing asset.
Existing archives, extracted datasets, and source trees are never overwritten.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import zipfile

REVISION = '5a4551262d659c6d93dd6c50ff814e028554fbf3'
DATASETS = {
    'imagenet-r': ('1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR', 200),
    'imagenet-a': ('19l52ua_vvTtttgVRziCZJjal0TPE9f2p', 200),
    'vtab': ('1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_', 50),
}
MODELS = ('vit_base_patch16_224', 'vit_base_patch16_224_in21k')
CIFAR_URL = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
CIFAR_MD5 = 'eb9058c3a382ffc7106e4002c42a8d85'
ASSETS = ('source', 'cifar100', *DATASETS, *MODELS)
PACKAGES = ('torch', 'torchvision', 'timm', 'numpy', 'scipy', 'tqdm', 'easydict', 'ftfy', 'gdown', 'huggingface_hub')


def digest(path, algorithm='sha256'):
    result = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def refresh(root):
    # Never follow symlinks into user-owned immutable caches/data.
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            os.utime(Path(base) / name, follow_symlinks=False)
    os.utime(root, follow_symlinks=False)


def inventory(root):
    return {str(p.relative_to(root)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
            for p in sorted(root.rglob('*')) if p.is_file()}


def unpack(archive, destination):
    destination.mkdir(parents=True, exist_ok=False)

    def target(name):
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('unsafe archive member: ' + name)
        return destination / relative

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                path = target(member.filename)
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError('archive symlink: ' + member.filename)
                if member.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as reader, path.open('xb') as writer:
                        shutil.copyfileobj(reader, writer, 1024 * 1024)
    else:
        with tarfile.open(archive) as source:
            for member in source:
                path = target(member.name)
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(member) as reader, path.open('xb') as writer:
                        shutil.copyfileobj(reader, writer, 1024 * 1024)
                else:
                    raise ValueError('nonregular archive member: ' + member.name)
    refresh(destination)


def resolve_models(root):
    import timm
    models = {}
    for name in MODELS:
        model = timm.create_model(name, pretrained=False)
        models[name] = dict(model.pretrained_cfg)
        del model
    exclusive_json(root / 'd/preparation/model-configs.json', models)
    return models


def download_url(url, output):
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_name(output.name + '.partial')
    with urllib.request.urlopen(url, timeout=120) as response, partial.open('xb') as stream:
        shutil.copyfileobj(response, stream, 1024 * 1024)
    partial.rename(output)
    os.utime(output)
    return {'url': url, 'path': str(output), 'bytes': output.stat().st_size,
            'hash_status': 'pending CPU preparation'}


def download(name, root, source_archive):
    archives = root / 'data/sema/archives'
    if name == 'source':
        if not source_archive.is_file():
            raise FileNotFoundError(source_archive)
        return {'path': str(source_archive), 'revision': REVISION, 'hash_status': 'pending CPU preparation'}
    if name == 'cifar100':
        return download_url(CIFAR_URL, archives / 'cifar-100-python.tar.gz')
    if name in DATASETS:
        import gdown
        file_id, classes = DATASETS[name]
        output = archives / (name + '.archive')
        if output.exists():
            raise FileExistsError(output)
        partial = output.with_name(output.name + '.partial')
        if partial.exists():
            raise FileExistsError(partial)
        result = gdown.download(id=file_id, output=str(partial), quiet=False, resume=False)
        if result is None:
            raise RuntimeError('gdown returned no file for official Drive ID ' + file_id)
        partial.rename(output)
        os.utime(output)
        return {'url': 'https://drive.google.com/file/d/' + file_id + '/view',
                'path': str(output), 'expected_classes': classes, 'bytes': output.stat().st_size,
                'hash_status': 'pending CPU preparation'}
    from huggingface_hub import snapshot_download
    config = json.loads((root / 'd/preparation/model-configs.json').read_text())[name]
    if config.get('hf_hub_id'):
        repo = config['hf_hub_id']
        # timm's default lookup is main. snapshot_download records its resolved
        # immutable commit and creates the corresponding offline main cache ref.
        snapshot = Path(snapshot_download(repo_id=repo, revision='main',
                        allow_patterns=['config.json', 'pytorch_model.bin', 'model.safetensors'],
                        max_workers=1))
        result = {'repo_id': repo, 'revision': snapshot.name, 'snapshot': str(snapshot)}
    elif config.get('url'):
        from urllib.parse import urlparse
        path = root / 'torch_cache/hub/checkpoints' / Path(urlparse(config['url']).path).name
        path.parent.mkdir(parents=True, exist_ok=True)
        result = download_url(config['url'], path)
    else:
        raise ValueError('pretrained config has no download source: ' + name)
    result['pretrained_cfg'] = config
    exclusive_json(root / 'd/preparation' / (name + '-download.json'), result)
    return result


def prepare_dataset(name, root, verify_existing=False):
    from torchvision.datasets import CIFAR100, ImageFolder
    data = root / 'data/sema'
    archive = data / 'archives' / ('cifar-100-python.tar.gz' if name == 'cifar100' else name + '.archive')
    if not archive.is_file():
        raise FileNotFoundError('missing official archive: ' + str(archive))
    destination = data / ('cifar-100-python' if name == 'cifar100' else name)
    if destination.exists() and not verify_existing:
        raise FileExistsError(destination)
    staging = data / ('.extract-' + name + '-' + str(os.getpid()))
    archive_hash = digest(archive)
    if name == 'cifar100' and digest(archive, 'md5') != CIFAR_MD5:
        raise ValueError('CIFAR100 official archive MD5 mismatch')
    unpack(archive, staging)
    if name == 'cifar100':
        candidate = staging / 'cifar-100-python'
        datasets = {split: CIFAR100(staging, train=split == 'train', download=False)
                    for split in ('train', 'test')}
        counts = {split: len(dataset) for split, dataset in datasets.items()}
        if counts != {'train': 50000, 'test': 10000}:
            raise ValueError('CIFAR100 count mismatch: ' + str(counts))
        classes = {split: len(dataset.classes) for split, dataset in datasets.items()}
        if classes != {'train': 100, 'test': 100}:
            raise ValueError('CIFAR100 class mismatch')
        details = {'images': counts, 'classes': classes}
    else:
        # Only unwrap packaging folders. Never derive a split or relabel data.
        candidates = [p.parent for p in staging.rglob('train')
                      if p.is_dir() and (p.parent / 'test').is_dir()]
        if len(candidates) != 1:
            raise ValueError(f'{name}: expected exactly one official train/test root, found {candidates}')
        candidate = candidates[0]
        datasets = {split: ImageFolder(candidate / split) for split in ('train', 'test')}
        expected = DATASETS[name][1]
        if any(len(dataset.classes) != expected for dataset in datasets.values()):
            raise ValueError(f'{name}: expected {expected} classes in each split')
        if datasets['train'].class_to_idx != datasets['test'].class_to_idx:
            raise ValueError(name + ': train/test class-index mismatch')
        details = {'images': {s: len(d) for s, d in datasets.items()},
                   'classes': {s: len(d.classes) for s, d in datasets.items()},
                   'class_to_idx': datasets['train'].class_to_idx}
    del datasets
    files = inventory(candidate)
    if destination.exists():
        if inventory(destination) != files:
            raise ValueError('Existing destination differs from official archive: ' + str(destination))
        details['recovery_archive_extract'] = str(candidate)
    else:
        candidate.rename(destination)
    # A flat archive makes candidate == staging, so rename removes staging.
    # Keep a recovery extraction as evidence; never overwrite existing assets.
    if staging.exists():
        for path in sorted(staging.rglob('*'), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        if not any(staging.iterdir()):
            staging.rmdir()
    refresh(destination)
    return {'path': str(destination), 'archive': str(archive), 'archive_sha256': archive_hash,
            'files': files, **details}


def prepare_source(root, source_archive):
    destination = root / 'src/sema'
    if destination.exists():
        raise FileExistsError(destination)
    if not source_archive.is_file():
        raise FileNotFoundError(source_archive)
    with tarfile.open(source_archive) as source:
        # git archive records the full source commit in its global PAX header.
        if source.pax_headers.get('comment') != REVISION:
            raise ValueError('native git archive does not identify exact approved commit')
    unpack(source_archive, destination)
    return {'path': str(destination), 'revision': REVISION,
            'archive': str(source_archive), 'archive_sha256': digest(source_archive),
            'files': inventory(destination), 'execution_patch_applied': False}


def prepare_model(name, root):
    import timm
    receipt = json.loads((root / 'd/preparation' / (name + '-download.json')).read_text())
    model = timm.create_model(name, pretrained=True, num_classes=0)
    if model.num_features != 768:
        raise ValueError('unexpected ViT feature dimension')
    result = {'pretrained_cfg': dict(model.pretrained_cfg), 'download': receipt,
              'parameters': sum(p.numel() for p in model.parameters()), 'feature_dim': model.num_features}
    del model
    if 'snapshot' in receipt:
        result['files'] = inventory(Path(receipt['snapshot']))
        if not any(key.endswith(('.bin', '.safetensors')) for key in result['files']):
            raise ValueError('empty pretrained checkpoint snapshot')
    else:
        path = Path(receipt['path'])
        result['files'] = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--source-archive', type=Path, required=True)
    parser.add_argument('--phase', choices=('resolve', 'download', 'prepare'), required=True)
    parser.add_argument('--only', nargs='+', choices=ASSETS)
    parser.add_argument('--report', type=Path, help='new report path for an explicit retry; never overwrite')
    parser.add_argument('--verify-existing', action='store_true',
                        help='Verify a prior extraction against a fresh official archive extraction; never overwrite')
    args = parser.parse_args()
    root = args.work_root.resolve()
    if args.phase == 'download' and os.environ.get('SLURM_JOB_ID'):
        parser.error('downloads are permitted only on login nodes')
    if args.phase != 'download' and not os.environ.get('SLURM_JOB_ID'):
        parser.error('model resolution and preparation require CPU sbatch')
    os.environ['HF_HOME'] = str(root / 'hf_cache')
    os.environ['TORCH_HOME'] = str(root / 'torch_cache')
    if args.phase != 'download':
        os.environ['HF_HUB_OFFLINE'] = '1'
    report_path = args.report or root / 'd/preparation' / (args.phase + '.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the output before any mutation so duplicate submissions cannot run.
    with report_path.open('x') as report_stream:
        report = {'phase': args.phase, 'started_at': time.time(), 'argv': sys.argv,
                  'job_id': os.environ.get('SLURM_JOB_ID'), 'python': sys.version,
                  'runtime_smoke_passed': False, 'assets': {}, 'ok': False}
        try:
            report['packages'] = {name: importlib.metadata.version(name) for name in PACKAGES}
            if sys.version_info[:2] != (3, 11):
                raise ValueError('SEMA requires Python 3.11')
            for package, version in {'torch': '2.0.0', 'torchvision': '0.15.1',
                                     'timm': '0.9.8', 'numpy': '1.24.3'}.items():
                if report['packages'][package].split('+')[0] != version:
                    raise ValueError('wrong package version: ' + package)
            if args.phase == 'resolve':
                report['models'] = resolve_models(root)
                report['environment_freeze'] = subprocess.check_output(
                    ['uv', 'pip', 'freeze', '--python', sys.executable], text=True)
                report['ok'] = True
            else:
                for name in args.only or ASSETS:
                    try:
                        if args.phase == 'download':
                            item = download(name, root, args.source_archive)
                        elif name == 'source':
                            item = prepare_source(root, args.source_archive)
                        elif name in MODELS:
                            item = prepare_model(name, root)
                        else:
                            item = prepare_dataset(name, root, args.verify_existing)
                        report['assets'][name] = {'ok': True, **item}
                    except Exception:
                        report['assets'][name] = {'ok': False, 'error': traceback.format_exc()}
                    print(json.dumps({'asset': name, 'ok': report['assets'][name]['ok'],
                                      'error': report['assets'][name].get('error')}), flush=True)
                report['ok'] = all(item['ok'] for item in report['assets'].values())
                report['complete_asset_set'] = set(report['assets']) == set(ASSETS)
        except Exception:
            report['error'] = traceback.format_exc()
        finally:
            report['ended_at'] = time.time()
            json.dump(report, report_stream, indent=2)
            report_stream.write('\n')
            report_stream.flush()
            for owned in ('data/sema', 'hf_cache', 'torch_cache', 'd/preparation', 'envs/sema'):
                if (root / owned).exists():
                    refresh(root / owned)
    print(json.dumps({'report': str(report_path), 'ok': report['ok'],
                      'runtime_smoke_passed': False}), flush=True)
    # Download failures must not prevent independent CPU preparation; prepare's
    # nonzero status is the authoritative missing-assets gate, not smoke readiness.
    if not report['ok'] and args.phase != 'download':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
