#!/usr/bin/env python3
"""Reuse immutable official scorer references after exact released-ID checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {'ok': False, 'job_id': os.environ.get('SLURM_JOB_ID'), 'references': {}}
    try:
        for dataset, filename, split, url in (
            ('GQA', 'testdev_balanced_questions.json', 'test', 'https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip'),
            ('TextVQA', 'TextVQA_0.5.1_val.json', 'val', 'https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json')):
            source = (args.reference_root / filename).resolve(strict=True)
            native = json.loads(source.read_text())
            entries = native if dataset == 'GQA' else {str(row['question_id']): row for row in native['data']}
            expected = set(map(str, entries))
            for mode in ('Instructions_Single', 'Instructions_Multi'):
                path = args.work_root / 'data/smolora' / mode / dataset / (split + '.json')
                rows = json.loads(path.read_text())
                ids = [str(row['question_id']) for row in rows]
                if len(ids) != len(set(ids)) or set(ids) != expected:
                    raise ValueError(f'{dataset}/{mode}: released question IDs differ from the complete native scorer references')
            target = args.work_root / 'data/llava' / dataset / filename
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
            os.utime(target, follow_symlinks=False)
            report['references'][dataset] = {'path': str(target), 'read_only_source': str(source),
                                            'sha256': sha256(source), 'questions': len(expected),
                                            'canonical_source_url': url,
                                            'verification': 'cached bytes hashed; exact required IDs in both released modes; no fresh network byte comparison'}
        report['ok'] = True
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as destination:
            json.dump(report, destination, indent=2)
            destination.write('\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
