#!/usr/bin/env python3
"""Audit every image reference in the approved SMoLoRA single/multi inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


UPSTREAM = {'ScienceQA': 'test', 'TextVQA': 'val', 'Flickr30k': 'val',
            'ImageNet': 'test', 'GQA': 'test', 'VQAv2': 'val'}
ZERO_SHOT = {'VizWiz': 'val', 'TextCaps': 'val', 'OCRVQA': 'test'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    required = [(name, split) for name, test in UPSTREAM.items() for split in ('train', test)]
    required += list(ZERO_SHOT.items())
    required += [('Places365', split) for split in ('train_5shot', 'train_10shot', 'val')]
    cache = {}
    results = []
    for mode in ('Instructions_Single', 'Instructions_Multi'):
        for dataset, split in required:
            path = args.annotations / mode / dataset / (split + '.json')
            entry = {'json': str(path), 'mode': mode, 'dataset': dataset, 'split': split}
            if not path.is_file():
                entry.update(ok=False, error='required annotation missing')
                results.append(entry)
                continue
            payload = path.read_bytes()
            rows = json.loads(payload)
            if not isinstance(rows, list) or not rows:
                raise ValueError('expected nonempty annotation list: ' + str(path))
            references = Counter(row['image'] for row in rows if row.get('image'))
            if any(not isinstance(ref, str) for ref in references):
                raise TypeError('image reference is not a string: ' + str(path))
            missing = []
            prefixes = Counter()
            for ref, count in references.items():
                target = args.image_root / ref
                key = str(target)
                if key not in cache:
                    cache[key] = target.is_file()
                if not cache[key]:
                    missing.append(ref)
                prefixes['/'.join(Path(ref).parent.parts[:2])] += count
            entry.update(ok=not missing, sha256=hashlib.sha256(payload).hexdigest(),
                         rows=len(rows), image_rows=sum(references.values()),
                         imageless_rows=len(rows) - sum(references.values()),
                         unique_images=len(references), missing_unique_images=len(missing),
                         missing_image_rows=sum(references[ref] for ref in missing),
                         missing_examples=missing[:20], prefix_two_levels=dict(sorted(prefixes.items())))
            results.append(entry)
            print(json.dumps({key: entry[key] for key in ('mode', 'dataset', 'split', 'rows', 'imageless_rows', 'missing_unique_images')}), flush=True)
    report = {'ok': all(row['ok'] for row in results), 'required_json_count': len(required) * 2,
              'image_root': str(args.image_root), 'annotations': str(args.annotations), 'files': results,
              'imageless_policy': 'valid ScienceQA rows retained; ours router uses approved native zero pixels only'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({'ok': report['ok'], 'report': str(args.output)}), flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
