#!/usr/bin/env python3
"""Extract official archives and prove every released C image reference exists."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

from prepare_llava_assets import sha256, unpack


def reference_checks(work, datasets):
    checks = []
    for mode in ('Instructions_Single', 'Instructions_Multi'):
        for dataset, splits in datasets.items():
            for split in splits:
                path = work / 'data/smolora' / mode / dataset / (split + '.json')
                rows = json.loads(path.read_text())
                references = {r['image'] for r in rows if r.get('image')}
                missing = sorted(ref for ref in references if not (work / 'data/llava' / ref).is_file())
                checks.append({'annotation': str(path), 'sha256': sha256(path), 'rows': len(rows),
                               'unique_images': len(references), 'imageless_rows': sum(not r.get('image') for r in rows),
                               'missing_unique_images': len(missing), 'missing_examples': missing[:20]})
    if any(c['missing_unique_images'] for c in checks):
        raise ValueError('official archive does not cover every released image reference: ' + json.dumps(checks))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--component', choices=('ScienceQA', 'TextVQA', 'VizWiz'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    work = args.work_root.resolve()
    root = work / 'data/llava'
    report = {'ok': False, 'component': args.component, 'job_id': os.environ.get('SLURM_JOB_ID'),
              'started_at': time.time(), 'archives': []}
    try:
        if args.component == 'ScienceQA':
            science = root / 'ScienceQA'
            split_path, problems_path = science / 'pid_splits.json', science / 'problems.json'
            splits, problems = json.loads(split_path.read_text()), json.loads(problems_path.read_text())
            report['metadata'] = {str(p): sha256(p) for p in (split_path, problems_path)}
            images = science / 'images'
            images.mkdir(exist_ok=False)
            for split in ('train', 'val', 'test'):
                archive = work / 'downloads' / f'ScienceQA-{split}.zip'
                required = {f"{split}/{qid}/{problems[str(qid)]['image']}"
                            for qid in splits[split] if problems[str(qid)]['image']}
                with zipfile.ZipFile(archive) as source:
                    members = [info.filename for info in source.infolist() if not info.is_dir()]
                missing = required.difference(members)
                if missing:
                    raise ValueError(f'{archive}: missing metadata references: {sorted(missing)[:20]}')
                # Official archives also contain choice images and image_2.png.
                # Retain all assets; image-question counts are not archive counts.
                staging = images / ('.extract-' + split)
                item = unpack(archive, staging, len(members), split + '/')
                item['metadata_image_questions'] = len(required)
                item['other_archive_files'] = len(members) - len(required)
                (staging / split).rename(images / split)
                staging.rmdir()
                item['destination'] = str(images / split)
                report['archives'].append(item)
            report['checks'] = reference_checks(work, {'ScienceQA': ('train', 'test')})
        elif args.component == 'TextVQA':
            text = root / 'TextVQA'
            text.mkdir(exist_ok=True)
            archive = work / 'downloads/TextVQA-train_val_images.zip'
            with zipfile.ZipFile(archive) as source:
                expected = sum(not info.is_dir() for info in source.infolist())
            staging = text / '.extract-textvqa'
            item = unpack(archive, staging, expected, 'train_images/')
            if (text / 'train_images').exists():
                raise FileExistsError(text / 'train_images')
            (staging / 'train_images').rename(text / 'train_images')
            staging.rmdir()
            item['destination'] = str(text / 'train_images')
            report['archives'].append(item)
            # Native TextCaps JSON uses a separate root for the same images.
            (root / 'Textcaps').symlink_to('TextVQA/train_images', target_is_directory=True)
            os.utime(root / 'Textcaps', follow_symlinks=False)
            report['shared_image_namespace'] = {'path': str(root / 'Textcaps'),
                                                'target': 'TextVQA/train_images'}
            report['checks'] = reference_checks(work, {'TextVQA': ('train', 'val'), 'TextCaps': ('val',)})
        else:
            # Official val.zip is shared with QualityIssues:7750 images,4319 VQA questions.
            item = unpack(work / 'downloads/VizWiz-val.zip', root / 'VizWiz', 7750, 'val/')
            report['official_archive_reference'] = 'https://vizwiz.org/tasks-and-datasets/image-quality-issues/'
            report['archives'].append(item)
            report['checks'] = reference_checks(work, {'VizWiz': ('val',)})
        # Touch only newly extracted data, never the reused metadata symlinks.
        retained = {'ScienceQA': root / 'ScienceQA/images', 'TextVQA': root / 'TextVQA/train_images',
                    'VizWiz': root / 'VizWiz'}[args.component]
        for base, directories, names in os.walk(retained, followlinks=False):
            for name in directories + names:
                os.utime(Path(base) / name, follow_symlinks=False)
        os.utime(retained, follow_symlinks=False)
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as destination:
            json.dump(report, destination, indent=2)
            destination.write('\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
