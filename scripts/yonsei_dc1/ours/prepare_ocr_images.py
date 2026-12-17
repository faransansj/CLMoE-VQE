#!/usr/bin/env python3
"""Plan on CPU, download official URLs on login, verify full C OCR coverage on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request

from prepare_llava_assets import sha256


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as destination:
        json.dump(payload, destination, indent=2)
        destination.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--phase', choices=('plan', 'download', 'verify'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    work = args.work_root.resolve()
    data_root = work / 'data/llava'
    if args.phase == 'plan':
        source = work / 'downloads/ocr-vqa-metadata/OCR-VQA-200K'
        metadata_path = source / 'dataset.json'
        metadata = json.loads(metadata_path.read_text())
        references, annotations = set(), []
        for mode in ('Instructions_Single', 'Instructions_Multi'):
            path = work / 'data/smolora' / mode / 'OCRVQA/test.json'
            rows = json.loads(path.read_text())
            mode_refs = {row['image'] for row in rows}
            references.update(mode_refs)
            annotations.append({'path': str(path), 'sha256': sha256(path), 'rows': len(rows), 'unique_images': len(mode_refs)})
        items = []
        for ref in sorted(references):
            path = Path(ref)
            if len(path.parts) != 3 or path.parts[:2] != ('OCR-VQA', 'images') or path.suffix != '.jpg':
                raise ValueError('unexpected native OCR image path: ' + ref)
            original = metadata[path.stem]['imageURL']
            parsed = urllib.parse.urlsplit(original)
            if parsed.scheme not in ('http', 'https') or not parsed.hostname:
                raise ValueError('official metadata does not contain an HTTP(S) image URL')
            url = urllib.parse.urlunsplit(parsed._replace(scheme='https'))
            items.append({'relative_path': ref, 'official_url': original, 'transport_url': url})
        target = data_root / 'OCR-VQA'
        target.mkdir(parents=True, exist_ok=False)
        (target / 'images').mkdir()
        shutil.copyfile(source / 'LICENCE.txt', target / 'LICENCE.txt')
        save(args.output, {'ok': True, 'metadata': str(metadata_path), 'metadata_sha256': sha256(metadata_path),
                           'official_loader_sha256': sha256(source / 'loadDataset.py'),
                           'license_sha256': sha256(source / 'LICENCE.txt'), 'annotations': annotations,
                           'image_count': len(items), 'items': items,
                           'transport_policy': 'HTTPS scheme only; original hostname/path/query and image bytes unchanged'})
        print(json.dumps({'ok': True, 'image_count': len(items), 'output': str(args.output)}))
    elif args.phase == 'download':
        if os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('network image downloads belong on a login node')
        if args.plan is None:
            parser.error('--plan is required for download')
        plan = json.loads(args.plan.read_text())
        if plan.get('ok') is not True:
            raise ValueError('OCR acquisition plan did not pass')
        started = time.time()

        def download(item):
            target = data_root / item['relative_path']
            record = dict(item)
            try:
                if target.exists() or target.with_suffix('.part').exists():
                    raise FileExistsError(target)
                digest = hashlib.sha256()
                size = 0
                partial = target.with_suffix('.part')
                with urllib.request.urlopen(item['transport_url'], timeout=30) as source, partial.open('xb') as destination:
                    record['resolved_url'] = source.geturl()
                    for block in iter(lambda: source.read(256 * 1024), b''):
                        destination.write(block)
                        digest.update(block)
                        size += len(block)
                partial.rename(target)
                record.update(ok=True, bytes=size, sha256=digest.hexdigest())
            except Exception as error:
                record.update(ok=False, error=type(error).__name__ + ': ' + str(error))
            return record

        records = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(download, item) for item in plan['items']]
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 500 == 0:
                    print(json.dumps({'completed': len(records), 'required': len(futures),
                                      'failed': sum(not r['ok'] for r in records)}), flush=True)
        records.sort(key=lambda row: row['relative_path'])
        report = {'ok': all(row['ok'] for row in records), 'plan_sha256': sha256(args.plan),
                  'started_at': started, 'ended_at': time.time(), 'images': records}
        save(args.output, report)
        print(json.dumps({'ok': report['ok'], 'images': len(records), 'failed': sum(not r['ok'] for r in records),
                          'receipt': str(args.output)}), flush=True)
        if not report['ok']:
            raise SystemExit(1)
    else:
        if args.plan is None or args.receipt is None:
            parser.error('--plan and --receipt are required for verify')
        from PIL import Image
        plan = json.loads(args.plan.read_text())
        receipt = json.loads(args.receipt.read_text())
        if receipt['plan_sha256'] != sha256(args.plan):
            raise ValueError('download receipt belongs to a different plan')
        received = {row['relative_path']: row for row in receipt['images']}
        checks = []
        for item in plan['items']:
            path = data_root / item['relative_path']
            row = received[item['relative_path']]
            ok = row['ok'] and path.is_file() and path.stat().st_size == row['bytes'] and sha256(path) == row['sha256']
            check = {'relative_path': item['relative_path'], 'ok': bool(ok)}
            if ok:
                try:
                    with Image.open(path) as image:
                        image.convert('RGB').load()
                except Exception as error:
                    check.update(ok=False, decode_error=type(error).__name__ + ': ' + str(error))
            checks.append(check)
        report = {'ok': all(row['ok'] for row in checks), 'required_images': len(checks),
                  'missing_or_invalid': [row['relative_path'] for row in checks if not row['ok']],
                  'invalid_details': [row for row in checks if not row['ok']],
                  'plan_sha256': sha256(args.plan), 'receipt_sha256': sha256(args.receipt),
                  'annotations': plan['annotations']}
        save(args.output, report)
        print(json.dumps({'ok': report['ok'], 'required_images': len(checks),
                          'missing_or_invalid': len(report['missing_or_invalid']),
                          'output': str(args.output)}), flush=True)
        if not report['ok']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
