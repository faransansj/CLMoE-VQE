#!/usr/bin/env python3
"""Prepare approved immutable B assets and shared COCO/GQA/Flickr images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and '.cache' not in p.relative_to(root).parts)


def unpack(archive, destination, expected, prefix):
    if destination.exists():
        raise FileExistsError(destination)
    staging = destination.with_name(destination.name + '.partial-' + os.environ.get('SLURM_JOB_ID', str(os.getpid())))
    staging.mkdir(parents=True, exist_ok=False)
    archive_hash = sha256(archive)
    count = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            relative = Path(member.filename)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('unsafe archive member: ' + member.filename)
            if member.is_dir():
                continue
            if not member.filename.startswith(prefix):
                raise ValueError('unexpected archive prefix: ' + member.filename)
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
            count += 1
    if count != expected:
        raise ValueError(f'{archive}: {count} files, expected {expected}')
    staging.rename(destination)
    return {'archive': str(archive), 'sha256': archive_hash, 'files': count, 'destination': str(destination)}


def count_rows(path):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected nonempty JSON list: ' + str(path))
    return {'rows': len(rows), 'human_turns': sum(sum(c.get('from') == 'human' for c in r.get('conversations', [])) for r in rows),
            'image_rows': sum(bool(r.get('image')) for r in rows), 'sha256': sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--flickr-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.work_root.resolve()
    source = args.asset_root.resolve()
    output = root / 'assets-llava.json'
    if output.exists():
        raise FileExistsError(output)
    report = {'ok': False, 'started_at': time.time(), 'job': os.environ.get('SLURM_JOB_ID'),
              'asset_root': str(source), 'model_sources': json.loads((source / 'models/sources.json').read_text())}
    try:
        report['models'] = {}
        for name in ('vicuna', 'clip', 'projector'):
            model = source / 'models' / name
            inventory = files(model)
            if not inventory:
                raise ValueError('empty model: ' + str(model))
            report['models'][name] = {'path': str(model), 'files': {str(p.relative_to(model)): {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in inventory}}
        index = json.loads((source / 'models/vicuna/pytorch_model.bin.index.json').read_text())
        for shard in set(index['weight_map'].values()):
            if shard not in report['models']['vicuna']['files']:
                raise ValueError('missing Vicuna shard: ' + shard)
        cl4 = root / 'data/cl4vqa'
        if cl4.exists():
            raise FileExistsError(cl4)
        cl4.mkdir(parents=True)
        counts = {}
        tasks = ('recognition', 'location', 'judge', 'commonsense', 'count',
                 'action', 'color', 'type', 'subcategory', 'causal')
        for split in ('train', 'test'):
            shutil.copytree(source / 'CL4VQA' / split, cl4 / split)
            counts[split] = {str(p.relative_to(cl4 / split)): count_rows(p) for p in files(cl4 / split) if p.suffix == '.json'}
            required = {f'{split}_q_{task}.json' for task in tasks}
            if not required <= counts[split].keys():
                raise ValueError(f'CL4VQA {split}: missing task files {sorted(required - counts[split].keys())}')
        (cl4 / 'counts.json').write_text(json.dumps(counts, indent=2) + '\n')
        report['cl4vqa'] = counts
        images = root / 'data/llava'
        images.mkdir(parents=True, exist_ok=True)
        coco = images / 'COCO2014'
        coco.mkdir(exist_ok=False)
        report['coco'] = []
        for split, expected in (('train2014', 82783), ('val2014', 40504)):
            destination = coco / ('.extract-' + split)
            item = unpack(source / 'cache/coco2014_official' / (split + '.zip'), destination, expected, split + '/')
            (destination / split).rename(coco / split)
            destination.rmdir()
            item['destination'] = str(coco / split)
            report['coco'].append(item)
        report['gqa'] = unpack(source / 'cache/archives/62066d42bb385ac9.zip', images / 'GQA', 148854, 'images/')
        flickr = args.flickr_root.resolve(strict=True)
        flickr_count = sum(p.is_file() for p in flickr.iterdir())
        if flickr_count != 31014:
            raise ValueError(f'Flickr30k files {flickr_count}, expected 31014')
        (images / 'flickr30k').symlink_to(flickr, target_is_directory=True)
        report['flickr'] = {'path': str(flickr), 'files': flickr_count, 'read_only_reuse': True}
        # New files need NAS retention timestamps; never follow reuse symlinks.
        for prepared in (cl4, images):
            for base, dirs, names in os.walk(prepared, followlinks=False):
                for name in dirs + names:
                    os.utime(Path(base) / name, follow_symlinks=False)
        report['ok'] = True
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        with output.open('x') as handle:
            json.dump(report, handle, indent=2)
            handle.write('\n')
        print(json.dumps({'ok': report['ok'], 'report': str(output), 'error': report.get('error')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
