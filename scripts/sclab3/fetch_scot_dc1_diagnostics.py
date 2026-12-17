#!/usr/bin/env python3
"""User-operated, pinned SCLAB checkpoint, evaluation or training-asset download."""
import argparse
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/midori/Projects/CLMoE-VQE/artifacts/sclab3')
REMOTE_MANIFEST = '/home/user/midori/logs/DC01-scot-export-20261103-125530-QfZvG2/manifest.json'
MANIFEST_SHA256 = '9b2e8cdb9a787a6b2d63e3ae9fdc727a1c425208acac1000f4897eb5a40764ea'
SOURCE_PAIR = '/data/midori/runs/scot-dual-amp-smoke-20261102-183711-dflye373'
TOTAL_BYTES = 5390642031
NAMES = ['pair.json'] + [variant + '/' + name
    for variant in ('public', 'paper') for name in (
        'manifest.json', 'run.log', 'exit_code', 'started_at', 'finished_at',
        'amp-audit-summary.json', 'amp-step-audit.jsonl', 'snap/results_matrix.json',
        'snap/initial_weights.pth', 'snap/q_recognition_LAST.pth', 'snap/final_model_tv.pth')]
SFTP_COMMAND = ['sftp', '-o', 'BatchMode=no', '-o', 'PreferredAuthentications=password',
                '-o', 'PubkeyAuthentication=no', '-o', 'NumberOfPasswordPrompts=1',
                '-o', 'ConnectTimeout=15', '-b', '-', 'user@165.132.172.62']
CHECKPOINT_PROFILE = dict(step='DC02', manifest=REMOTE_MANIFEST, sha256=MANIFEST_SHA256,
    kind='SCoT-DC1-checkpoint-diagnostic-transfer', names=NAMES, total_bytes=TOTAL_BYTES,
    prefix='scot-dc1-download-', explicit_sources=False)
TASKS = ['q_recognition', 'q_location', 'q_judge', 'q_commonsense', 'q_count',
         'q_action', 'q_color', 'q_type', 'q_subcategory', 'q_causal']
EVALUATION_NAMES = ['datasets/' + name for name in ('QuesId_task_map.json', 'ImgId_cate_map.json')]
EVALUATION_NAMES += ['datasets/vqa/' + name for name in (
    'karpathy_train.json', 'karpathy_val.json', 'karpathy_test.json',
    'v2_mscoco_train2014_annotations.json', 'v2_mscoco_val2014_annotations.json',
    'trainval_ans2label.json', 'trainval_label2ans.json')]
EVALUATION_NAMES += ['datasets/vqa/Partition_Q/karpathy_test_' + task + '.json' for task in TASKS]
EVALUATION_NAMES += ['datasets/COCO/features/val2014_obj36.h5']
EVALUATION_NAMES += ['models/t5-base/' + name for name in (
    'config.json', 'pytorch_model.bin', 'special_tokens_map.json', 'spiece.model', 'tokenizer_config.json')]
EVALUATION_NAMES += ['provenance/' + variant + '/' + name
    for variant in ('public', 'paper') for name in (
        'parsed-args.json', 'runtime-packages.json', 'preflight-model-config.json')]
EVALUATION_PROFILE = dict(step='DC04',
    manifest='/home/user/midori/logs/DC03-scot-eval-assets-20261103-152608-QIgMuw/manifest.json',
    sha256='2fc08dcfc26df7f6dd316600076efc45c4de042fb1e992815b9116b4b7114231',
    kind='SCoT-DC1-native-evaluation-assets', names=EVALUATION_NAMES, total_bytes=14191267362,
    prefix='scot-dc1-eval-download-', explicit_sources=True)
TRAINING_NAMES = ['datasets/vqa/Partition_Q/' + split + '_' + task + '.json'
                  for split in ('karpathy_train', 'karpathy_val') for task in TASKS]
TRAINING_NAMES += ['datasets/COCO/features/train2014_obj36.h5']
TRAINING_PROFILE = dict(step='DC06',
    manifest='/home/user/midori/logs/DC05-scot-train-assets-20261103-161829-fZfCnc/manifest.json',
    sha256='f8b45944fb4d4c3055ceb29f9cba65ab0d0eaf0a4cfb3bb9f7b5e8c908cdc202',
    kind='SCoT-DC1-native-training-assets', names=TRAINING_NAMES, total_bytes=25381935328,
    prefix='scot-dc1-train-download-', explicit_sources=True)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def validate_manifest(path, profile=CHECKPOINT_PROFILE):
    if digest(path) != profile['sha256']:
        raise ValueError('Export manifest SHA256 mismatch')
    record = json.loads(path.read_text())
    if (record.get('kind') != profile['kind']
            or record.get('source_pair') != SOURCE_PAIR):
        raise ValueError('Unexpected source pair or manifest kind')
    files = record['files']
    if len(files) != len(profile['names']) or {item['path'] for item in files} != set(profile['names']):
        raise ValueError('Manifest must contain exactly the approved relative paths')
    for item in files:
        if type(item['bytes']) is not int or item['bytes'] < 0:
            raise ValueError('Invalid source file size')
        if not isinstance(item['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', item['sha256']):
            raise ValueError('Invalid source file digest')
        if profile['explicit_sources']:
            source = item.get('source')
            if (not isinstance(source, str) or not source.startswith('/')
                    or '..' in source.split('/') or any(ord(c) < 32 or c in '"\\' for c in source)):
                raise ValueError('Unsafe source path in authenticated manifest')
    if sum(item['bytes'] for item in files) != profile['total_bytes']:
        raise ValueError('Unexpected total byte count')
    if profile['kind'] == EVALUATION_PROFILE['kind']:
        if (record.get('test') != 'karpathy_test' or record.get('valid_topk') != 100
                or record.get('tasks') != TASKS or record.get('feature_source_counts') != {'val2014': 1000}):
            raise ValueError('Evaluation contract differs from the observed native smoke')
        selected = record.get('selected_question_ids', {})
        if set(selected) != set(TASKS) or any(not isinstance(selected[t], list) or len(selected[t]) != 100 for t in TASKS):
            raise ValueError('Missing original100 question IDs per task')
    if profile['kind'] == TRAINING_PROFILE['kind']:
        expected = dict(train='karpathy_train', valid='karpathy_val', test='karpathy_test',
                        train_topk=160, valid_topk=100, epochs=1, seed=66666)
        if (record.get('training_contract') != expected or record.get('tasks') != TASKS
                or record.get('prerequisite_evaluation_manifest_sha256') != EVALUATION_PROFILE['sha256']):
            raise ValueError('Training contract differs from the approved control smoke')
        partitions = record.get('partitions', {})
        if set(partitions) != set(TRAINING_NAMES[:-1]):
            raise ValueError('Missing complete train/validation partition records')
        for name, partition in partitions.items():
            rows = partition.get('rows')
            sources = partition.get('feature_source_counts', {})
            if (type(rows) is not int or rows <= 0 or not sources
                    or not set(sources) <= {'train2014', 'val2014'}
                    or any(type(n) is not int or n <= 0 for n in sources.values())
                    or sum(sources.values()) != rows):
                raise ValueError('Invalid training partition feature sources: ' + name)
        runs = record.get('original_run_manifest_sha256', {})
        if (set(runs) != {'public', 'paper'}
                or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in runs.values())):
            raise ValueError('Missing original paired run provenance')
    return files


def fetch(stage, profile=CHECKPOINT_PROFILE):
    log_path = stage / (profile['step'] + '-fetch.log')
    with log_path.open('x', encoding='utf-8') as log:
        def emit(text):
            print(text, flush=True)
            log.write(text + '\n')
            log.flush()

        def sftp(commands):
            with subprocess.Popen(SFTP_COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as process:
                process.stdin.write('\n'.join(commands + ['bye']) + '\n')
                process.stdin.close()
                for line in process.stdout:
                    emit(line.rstrip('\n'))
                code = process.wait()
                if code:
                    raise RuntimeError('SFTP failed with exit ' + str(code) + '; partial stage preserved')

        emit('LOCAL_STAGE: ' + str(stage))
        emit('Manifest authentication first; enter the password only at the local SSH prompt.')
        manifest = stage / 'export-manifest.json'
        sftp(['get "' + profile['manifest'] + '" "' + str(manifest) + '"'])
        files = validate_manifest(manifest, profile)
        if shutil.disk_usage(stage).free < profile['total_bytes'] + 1024**3:
            raise RuntimeError('Insufficient local space for payload plus1GiB reserve')
        bundle = stage / 'bundle'
        bundle.mkdir()
        commands = []
        for item in files:
            name = item['path']
            destination = bundle / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = item['source'] if profile['explicit_sources'] else SOURCE_PAIR + '/' + name
            commands.append('get "' + source + '" "' + str(destination) + '"')
        emit('Fetching ' + str(len(files)) + ' files, ' + str(profile['total_bytes']) + ' bytes; a second password prompt is expected.')
        sftp(commands)
        for item in files:
            path = bundle / item['path']
            if path.is_symlink() or not path.is_file() or path.stat().st_size != item['bytes']:
                raise ValueError('Downloaded file size/type mismatch: ' + item['path'])
            if digest(path) != item['sha256']:
                raise ValueError('Downloaded file SHA256 mismatch: ' + item['path'])
            emit('VERIFIED: ' + item['path'])
        receipt = dict(kind='SCoT-verified-local-transfer', source_pair=SOURCE_PAIR,
                       manifest_sha256=profile['sha256'], files=len(files), bytes=profile['total_bytes'],
                       bundle=str(bundle), dc1_transferred=False, payload_kind=profile['kind'])
        with (stage / 'verified.json').open('x') as stream:
            json.dump(receipt, stream, indent=2)
            stream.write('\n')
        emit('LOCAL_BUNDLE: ' + str(bundle))
        emit('MANIFEST_SHA256: ' + profile['sha256'])
        emit('VERIFIED_FILES: ' + str(len(files)))
        emit('DOWNLOAD_ONLY: no training, source changes or DC1 upload')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--evaluation-assets', action='store_true',
                       help='DC04: fetch the authenticated31-file original evaluation payload')
    modes.add_argument('--training-assets', action='store_true',
                       help='DC06: fetch the authenticated21-file additional training payload')
    options = parser.parse_args()
    profile = (TRAINING_PROFILE if options.training_assets else
               EVALUATION_PROFILE if options.evaluation_assets else CHECKPOINT_PROFILE)
    stage = None
    code = 1
    try:
        if socket.gethostname() == 'user-G5500-V7' or not ROOT.is_dir():
            raise RuntimeError('WRONG_MACHINE: run on the local project PC')
        if not sys.stdin.isatty():
            raise RuntimeError('INTERACTIVE_TERMINAL_REQUIRED: run from your local terminal')
        if shutil.disk_usage(ROOT).free < profile['total_bytes'] + 1024**3:
            raise RuntimeError('Insufficient local space for payload plus1GiB reserve')
        stage = Path(tempfile.mkdtemp(prefix=profile['prefix'], dir=ROOT))
        fetch(stage, profile)
        code = 0
    except Exception as error:
        print('ERROR:', type(error).__name__ + ':', str(error), file=sys.stderr, flush=True)
    finally:
        print('LOG:', str(stage / (profile['step'] + '-fetch.log')) if stage else 'NOT_CREATED (preflight)', flush=True)
        print('DONE ' + profile['step'] + ' exit=' + str(code), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
