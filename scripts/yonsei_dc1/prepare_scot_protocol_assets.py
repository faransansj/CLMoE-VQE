#!/usr/bin/env python3
"""Prepare isolated SCoT fold sources and exact native selections on an allocated CPU."""
import argparse
import ast
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import traceback
import zipfile

from diagnose_scot_predictions import load_json, require, sha256
from run_scot_initialization_control import authenticate_inputs, save_json
from scot_protocol import authenticate_readiness, ids_digest


NEXT_OE_REVISION = 'a83f8f581191da07675e0fc83074e0dfcf907273'


def literal(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing native literal: ' + name)


def record(path):
    path = path.resolve(strict=True)
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Input changed during hash')
    return str(path), dict(size=after.st_size, mtime_ns=after.st_mtime_ns, sha256=digest)


def extract_one(archive, suffix, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            matches = [name for name in source.namelist() if name.endswith(suffix) and not name.startswith('__MACOSX/')]
            require(len(matches) == 1, 'Expected one archive member: ' + suffix)
            with source.open(matches[0]) as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
    else:
        with tarfile.open(archive) as source:
            matches = [item for item in source.getmembers() if item.isfile() and item.name.endswith(suffix)]
            require(len(matches) == 1, 'Expected one archive member: ' + suffix)
            with source.extractfile(matches[0]) as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer)


def prepare_nextqa(options, datasets, tasks, inputs):
    require(options.nextqa_assets is not None, 'NExT-QA asset directory required')
    assets = options.nextqa_assets.resolve(strict=True)
    partitions = assets / 'NExT-OE.zip'
    metadata = assets / 'next-oe-a83f8f5.tar.gz'
    for archive in dict.fromkeys([partitions, metadata, *options.feature_archive, *options.feature_file]):
        key, item = record(archive)
        inputs[key] = item
    target = datasets / 'nextqa'
    for split in ('train', 'val', 'test'):
        for task in tasks:
            relative = f'Partition_Q/{split}_{task}.csv'
            extract_one(partitions, '/'+relative, target/relative)
        extract_one(metadata, '/dataset/nextqa/'+split+'.csv', target/(split+'.csv'))
    extract_one(metadata, '/dataset/nextqa/add_reference_answer_test.json', target/'add_reference_answer_test.json')
    for split in ('train', 'val', 'test'):
        filename = f'app_mot_{split}.h5'
        candidates = []
        for archive in options.feature_archive:
            with zipfile.ZipFile(archive) as source:
                if any(name.endswith('/'+filename) or name == filename for name in source.namelist()):
                    candidates.append(archive)
        direct = [path for path in options.feature_file if path.name == filename]
        require(len(candidates) + len(direct) == 1, 'Need exactly one attributed feature source for ' + filename)
        destination = target/'vid_feat'/filename
        if direct:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with direct[0].open('rb') as reader, destination.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
        else:
            extract_one(candidates[0], filename, destination)
    return target


def selection(datasets, dataset, tasks, groups):
    if dataset == 'nextqa':
        import pandas as pd
    selections = {}
    owner = {category: group for group, categories in groups.items() for category in categories}
    require(len(owner) == 80 and sum(map(len, groups.values())) == 80, 'Native category groups are not disjoint')
    image_map = load_json(datasets/'ImgId_cate_map.json') if dataset == 'vqav2' else None
    required_videos = {}
    for split in ('train', 'val', 'test'):
        result = {}
        split_ids = set()
        videos = set()
        metadata = None
        if dataset == 'nextqa':
            rows = pd.read_csv(datasets/'nextqa'/f'{split}.csv').to_dict('records')
            metadata = {}
            for row in rows:
                metadata.setdefault(str(row['video'])+'_'+str(row['qid']), []).append(row)
            if split != 'train':
                require(all(len(value) == 1 for value in metadata.values()), 'Duplicate evaluation metadata IDs')
        for task in tasks:
            if dataset == 'vqav2':
                path = datasets/'vqa/Partition_Q'/f'karpathy_{split}_{task}.json'
                rows = load_json(path)
            else:
                path = datasets/'nextqa/Partition_Q'/f'{split}_{task}.csv'
                rows = pd.read_csv(path).to_dict('records')
            all_ids = []
            grouped = {name: [] for name in groups}
            excluded = 0
            repeated_training_ids = []
            metadata_last_wins_mismatches = []
            for row in rows:
                category = image_map.get(row['img_id']) if image_map is not None else row['bigCate']
                if category not in owner:
                    excluded += 1
                    continue
                qid = row['question_id'] if image_map is not None else str(row['video'])+'_'+str(row['qid'])
                if qid in split_ids:
                    require(dataset == 'nextqa' and split == 'train', 'Duplicate evaluation/task ID: '+str(qid))
                    repeated_training_ids.append(qid)
                split_ids.add(qid)
                if metadata is not None:
                    require(qid in metadata, 'Partition ID absent from original metadata')
                    fields = ('video', 'qid', 'question', 'answer', 'type')
                    require(any(all(row[field] == candidate[field] for field in fields)
                                for candidate in metadata[qid]), 'Partition/metadata mismatch: '+qid)
                    if any(row[field] != metadata[qid][-1][field] for field in fields):
                        metadata_last_wins_mismatches.append(qid)
                    require(row['type'] == task, 'Question type differs from partition')
                    videos.add(str(row['video']))
                all_ids.append(qid)
                grouped[owner[category]].append(qid)
            def pack(ids):
                require(ids, 'Empty native selection: '+split+'/'+task)
                item = {'count': len(ids), 'ids_sha256': ids_digest(ids)}
                if split == 'test':
                    item['ids'] = ids
                return item
            result[task] = {'all': pack(all_ids), 'groups': {name:pack(ids) for name,ids in grouped.items()},
                            'partition_sha256': sha256(path), 'raw_count':len(rows), 'excluded_count':excluded}
            if dataset == 'nextqa':
                # Native training retains all rows; its root metadata dictionary
                # takes the last duplicate. Do not silently deduplicate either.
                result[task].update(repeated_training_ids=repeated_training_ids,
                                    metadata_last_wins_mismatches=metadata_last_wins_mismatches)
        selections[split] = result
        required_videos[split] = videos
    return selections, required_videos


def verify_nextqa_features(datasets, required):
    import h5py
    import numpy as np
    report = {}
    for split, needed in required.items():
        path = datasets/'nextqa/vid_feat'/f'app_mot_{split}.h5'
        with h5py.File(path, 'r') as source:
            ids = [str(value) for value in source['ids'][:]]
            features = source['feat']
            require(len(ids) == len(set(ids)) == len(features), 'Duplicate or unmatched feature IDs')
            require(features.shape[1:] == (16,4096), 'Expected native appearance+motion feature shape16x4096')
            require(not needed.difference(ids), 'Missing native video features')
            for index in range(len(ids)):
                require(np.isfinite(features[index]).all(), 'Nonfinite video features')
            report[split] = {'required_videos':len(needed), 'feature_videos':len(ids), 'shape':list(features.shape)}
    return report


def run(options, report):
    originals = {variant:authenticate_inputs(options.original_workspace, options.checkpoint_stage,
                                            options.assets_stage, variant, 'full') for variant in ('public','paper')}
    report.update(kind='SCoT-extended-protocol-readiness', dataset=options.dataset,
                  original_control={'workspace':str(options.original_workspace.resolve()),
                                    'checkpoint_stage':str(options.checkpoint_stage.resolve()),
                                    'assets_stage':str(options.assets_stage.resolve())},
                  original_readiness_sha256=sha256(options.original_workspace/'readiness.json'))
    original = originals['public']
    filename = 'Question_type.py' if options.dataset == 'vqav2' else 'Question_type_nextqa.py'
    tasks = literal(original['code']/filename, 'All_task' if options.dataset == 'vqav2' else 'All_Q')
    groups = literal(original['code']/filename, 'Category_splits' if options.dataset == 'vqav2' else 'All_V')
    report.update(tasks=tasks, groups=groups, model=str(original['model']),
                  model_files_sha256=original['manifest']['model']['files_sha256'],
                  environment=original['manifest']['environment'], sources={}, inputs={})
    datasets = options.output/'datasets'
    if options.dataset == 'vqav2':
        datasets.symlink_to(original['datasets'], target_is_directory=True)
    else:
        datasets.mkdir()
        prepare_nextqa(options, datasets, tasks, report['inputs'])
    report['datasets'] = str(datasets)
    patchdir = options.output/'patches'
    patchdir.mkdir()
    names = ['0004-composition-execution.patch', '0005-composition-paper-cosine.patch'] if options.dataset == 'vqav2' else [
        '0006-nextqa-execution.patch', '0007-nextqa-paper-consolidation.patch']
    for name in names:
        shutil.copyfile(options.patches/name, patchdir/name)
    for variant, authenticated in originals.items():
        code = options.output/'sources'/variant
        code.mkdir(parents=True)
        for name in authenticated['manifest']['source_files_sha256']:
            target = code/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(authenticated['code']/name, target)
        applied = []
        for name in names[:1 if variant == 'public' else 2]:
            path = patchdir/name
            subprocess.run(['git','apply','--check',str(path)],cwd=code,check=True)
            subprocess.run(['git','apply',str(path)],cwd=code,check=True)
            applied.append({'path':str(path),'sha256':sha256(path)})
        (code/'datasets').symlink_to(datasets, target_is_directory=True)
        (code/'models').mkdir()
        (code/'models/t5-base').symlink_to(original['model'], target_is_directory=True)
        files = {name:sha256(code/name) for name in authenticated['manifest']['source_files_sha256']}
        report['sources'][variant] = {'code':str(code), 'files_sha256':files, 'patches':applied}
    if options.dataset == 'nextqa':
        import importlib.metadata
        report['nextqa_packages'] = {name:importlib.metadata.version(name)
                                    for name in ('pandas','nltk','pytz','joblib')}
        resources = options.output/'nltk_data'
        archive = Path(report['sources']['public']['code'])/'VL-T5/nextqa/nltk_data/tokenizers/punkt_tab.zip'
        for filename in ('collocations.tab','sent_starters.txt','abbrev_types.txt','ortho_context.tab'):
            destination = resources/'tokenizers/punkt_tab/english'/filename
            extract_one(archive, 'punkt_tab/english/'+filename, destination)
            key, evidence = record(destination)
            report['inputs'][key] = evidence
        report['nltk_data'] = str(resources)
    report['selection'], required_videos = selection(datasets, options.dataset, tasks, groups)
    if options.dataset == 'vqav2':
        for task in tasks:
            require(report['selection']['test'][task]['all']['ids'] == original['readiness']['evaluation_subset'][task]['selected_question_ids'],
                    'Fold all-category selection differs from authenticated standard selection')
        for stage, export in ((original['assets_stage'], original['asset_export']),
                              (original['training_stage'], load_json(original['training_stage']/'export-manifest.json'))):
            for item in export['files']:
                if item['path'].startswith('datasets/'):
                    path = stage/'bundle'/item['path']
                    key, evidence = record(path)
                    require(evidence['sha256'] == item['sha256'], 'Original export dataset content changed')
                    report['inputs'][key] = evidence
    else:
        report['features'] = verify_nextqa_features(datasets, required_videos)
        for path in (datasets/'nextqa').rglob('*'):
            if path.is_file():
                key, evidence = record(path)
                report['inputs'][key] = evidence
        report['annotation_revision'] = NEXT_OE_REVISION
    report['ok'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-workspace',type=Path,required=True)
    parser.add_argument('--checkpoint-stage',type=Path,required=True)
    parser.add_argument('--assets-stage',type=Path,required=True)
    parser.add_argument('--dataset',choices=('vqav2','nextqa'),required=True)
    parser.add_argument('--patches',type=Path,required=True)
    parser.add_argument('--nextqa-assets',type=Path)
    parser.add_argument('--feature-archive',type=Path,action='append',default=[])
    parser.add_argument('--feature-file',type=Path,action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    options = parser.parse_args()
    require(os.environ.get('SLURM_JOB_ID'), 'Prepare assets inside a SLURM CPU allocation')
    options.output = options.output.absolute()
    require(not os.path.lexists(options.output), 'Output already exists')
    options.output.mkdir(parents=True)
    report = {'ok':False}
    try:
        run(options,report)
        candidate = options.output/'readiness-candidate.json'
        save_json(candidate,report)
        for variant in ('public','paper'):
            authenticate_readiness(candidate,variant)
        candidate.rename(options.output/'readiness.json')
    except Exception as error:
        report.update(ok=False,error={'type':type(error).__name__,'message':str(error)})
        traceback.print_exc()
        path = options.output/'failure.json'
        save_json(path,report)
        print(json.dumps({'ok':False,'error':report['error'],'report':str(path)}),flush=True)
        return 1
    print(json.dumps({'ok':True,'readiness':str(options.output/'readiness.json'),
                      'test_count':sum(row['all']['count'] for row in report['selection']['test'].values())}),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
