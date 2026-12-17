"""Fixed contracts for the remaining SCoT VQA experiments; no protocol inference."""
from pathlib import Path
import hashlib
import json
import math
import os

from diagnose_scot_predictions import load_json, require, sha256
from run_scot_initialization_control import authenticate_inputs

PROTOCOLS = ('vqav2-standard', 'vqav2-composition', 'nextqa-standard', 'nextqa-composition')


def configure_nextqa_resources(ready):
    from importlib.metadata import version
    require(ready['dataset'] == 'nextqa', 'NextQA resources used with another dataset')
    packages = {name:version(name) for name in ('pandas','nltk','pytz','joblib')}
    require(packages == ready['nextqa_packages'], 'NextQA dependency versions differ from CPU readiness')
    resources = Path(ready['nltk_data']).resolve(strict=True)
    require(resources.is_dir(), 'Authenticated tokenizer resources are missing')
    os.environ['NLTK_DATA'] = str(resources)
    return packages


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def authenticate_readiness(path, variant):
    path = Path(path).resolve(strict=True)
    ready = load_json(path)
    require(ready.get('kind') == 'SCoT-extended-protocol-readiness' and ready.get('ok') is True,
            'Extended CPU readiness did not pass')
    require(ready['dataset'] in ('vqav2', 'nextqa') and variant in ('public', 'paper'), 'Unknown profile')
    original = ready['original_control']
    authenticate_inputs(Path(original['workspace']), Path(original['checkpoint_stage']),
                        Path(original['assets_stage']), variant, 'full')
    require(sha256(Path(original['workspace']) / 'readiness.json') == ready['original_readiness_sha256'],
            'Original full readiness changed')
    source = ready['sources'][variant]
    code = Path(source['code']).resolve(strict=True)
    require(code == path.parent / 'sources' / variant, 'Derived source is outside prepared workspace')
    actual_files = {str(item.relative_to(code)) for item in code.rglob('*') if item.is_file()}
    require(actual_files == set(source['files_sha256']), 'Derived source inventory changed')
    for name, expected in source['files_sha256'].items():
        require(sha256(code / name) == expected, 'Derived source changed: ' + name)
    for patch in source['patches']:
        require(sha256(Path(patch['path'])) == patch['sha256'], 'Recorded patch changed')
    for link, target in [('datasets', ready['datasets']), ('models/t5-base', ready['model'])]:
        require((code / link).is_symlink() and (code / link).resolve(strict=True) == Path(target).resolve(strict=True),
                'Derived source asset link changed: ' + link)
    for name, expected in ready['model_files_sha256'].items():
        require(sha256(Path(ready['model']) / name) == expected, 'Backbone asset changed: ' + name)
    for name, expected in ready['inputs'].items():
        source_path = Path(name)
        stat = source_path.stat()
        require(stat.st_size == expected['size'], 'Input size changed: ' + name)
        if source_path.suffix == '.h5':
            require(stat.st_mtime_ns == expected['mtime_ns'], 'CPU-certified feature mtime changed: ' + name)
        else:
            require(sha256(source_path) == expected['sha256'], 'Input content changed: ' + name)
    for task in ready['tasks']:
        row = ready['selection']['test'][task]
        all_ids = row['all']['ids']
        require(len(all_ids) == len(set(all_ids)) == row['all']['count'] and all_ids,
                'Invalid all-category evaluation IDs: ' + task)
        require(ids_digest(all_ids) == row['all']['ids_sha256'], 'Evaluation ID digest changed')
        union = set()
        for group in ready['groups']:
            item = row['groups'][group]
            ids = item['ids']
            require(ids and len(ids) == len(set(ids)) == item['count']
                    and ids_digest(ids) == item['ids_sha256'], 'Invalid group evaluation IDs')
            require(not union.intersection(ids), 'Evaluation groups overlap')
            union.update(ids)
        require(union == set(all_ids), 'Evaluation group union differs from all-category selection')
    return ready


def profile(ready, protocol, fold, scope):
    require(protocol in PROTOCOLS and scope in ('smoke', 'full'), 'Unknown execution profile')
    dataset, mode = protocol.split('-', 1)
    require(dataset == ready['dataset'], 'Readiness belongs to another dataset')
    composition = mode == 'composition'
    require((fold in ready['groups']) if composition else fold is None,
            'Composition needs a real holdout; standard must not specify a fold')
    require(dataset != 'nextqa' or scope == 'full', 'Native NExT-QA caps are ineffective; no capped smoke claim')
    tasks = ready['tasks']
    require(len(tasks) == (10 if dataset == 'vqav2' else 8), 'Unexpected task count')
    return dict(dataset=dataset, protocol=protocol, fold=fold, scope=scope,
                module=('vqacl_comp_tv' if composition else 'vqacl_tv') if dataset == 'vqav2' else 'nextqa_tv',
                code_subdir='VL-T5/src' if dataset == 'vqav2' else 'VL-T5/nextqa', tasks=tasks,
                seed=66666 if dataset == 'vqav2' else (6666 if composition else 10),
                comp_cate=fold if composition else ('G-1' if dataset == 'vqav2' else 'G5'),
                epochs=1 if scope == 'smoke' else 3,
                train_topk=160 if scope == 'smoke' else -1,
                valid_topk=100 if scope == 'smoke' else -1,
                m_size=5000 if dataset == 'vqav2' else 500,
                has_composition=composition,
                expected_group_segments=5 + (len(tasks)-1)*4 if composition else len(tasks)*5)


def native_flags(config, snap):
    flags = ['--distributed', '--multiGPU', '--optim', 'adamw', '--warmup_ratio', '0.1',
             '--clip_grad_norm', '5', '--lr', '1e-4', '--epochs', str(config['epochs']),
             '--num_workers', '4', '--backbone', 'models/t5-base', '--output', str(snap),
             '--num_beams', '5', '--batch_size', '80', '--valid_batch_size', '100',
             '--comp_cate', config['comp_cate'], '--now_train',
             *(['--memory'] if config.get('memory', True) else []), '--m_size', str(config['m_size']),
             '--seed', str(config['seed']), '--train_topk', str(config['train_topk']),
             '--valid_topk', str(config['valid_topk']), '--fp16']
    if config['dataset'] == 'vqav2':
        flags += ['--train', 'karpathy_train', '--valid', 'karpathy_val', '--test', 'karpathy_test']
    else:
        flags += ['--ifseed', '--proto_beta', '0.5', '--proto_alpha', '0.3', '--gradient_accumulation_steps', '1']
    return flags


def selected_ids(ready, task, subset, fold, scope, group=None):
    row = ready['selection']['test'][task]
    cap = 100 if scope == 'smoke' else None
    if group is not None:
        require(group in ready['groups'], 'Unknown evaluation group')
        return row['groups'][group]['ids'][:cap]
    if subset == 'all':
        return row['all']['ids'][:cap]
    require(fold in ready['groups'], 'Missing evaluation holdout')
    if subset == 'novel':
        return row['groups'][fold]['ids'][:cap]
    require(subset == 'seen', 'Unknown evaluation subset')
    return [qid for name in ready['groups'] if name != fold for qid in row['groups'][name]['ids'][:cap]]


def matrix_metrics(matrix, tasks, exclude_first=False):
    require(list(matrix) == list(tasks), 'Matrix stage order differs')
    evaluated = list(tasks[1:] if exclude_first else tasks)
    for index, stage in enumerate(tasks):
        expected = tasks[1:index+1] if exclude_first else tasks[:index+1]
        require(set(matrix[stage]) == set(expected), 'Incomplete or unexpected matrix row: ' + stage)
        require(all(isinstance(value, (int, float)) and math.isfinite(value)
                    for value in matrix[stage].values()), 'Nonfinite matrix score')
    final = matrix[tasks[-1]]
    forgotten = evaluated[:-1]
    return dict(AP=sum(final[task] for task in evaluated)/len(evaluated),
                Forget=sum(max(matrix[stage][task] for stage in tasks[tasks.index(task):-1])-final[task]
                           for task in forgotten)/len(forgotten),
                BWT=sum(final[task]-matrix[task][task] for task in forgotten)/len(forgotten))
