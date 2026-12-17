"""Protocol C paths, evidence and native budgets (SMoLoRA ba50e07).

No image substitution or partial full runs: each operation gates only its own
complete annotation files. ScienceQA's genuinely imageless rows remain native.
"""
import json
import math
import os
from pathlib import Path

from run_native_llava_train import sha256

TASKS = ('ScienceQA', 'TextVQA', 'Flickr30k', 'ImageNet', 'GQA', 'VQAv2')
ZERO_SHOT = ('VizWiz', 'TextCaps', 'OCRVQA')
DATASETS = TASKS + ZERO_SHOT + ('Places365',)
METHODS = ('ours', 'smolora', 'seqlora')
MODES = ('single', 'multi')
VARIANTS = ('native', 'oracle', 'image', 'question', 'random', 'uniform')
SPLITS = dict(zip(DATASETS, ('test', 'val', 'val', 'test', 'test', 'val', 'val', 'val', 'test', 'val')))
GENERATORS = dict(zip(DATASETS, ('model_vqa_science', 'model_text_vqa', 'model_caption',
    'model_vqa_cc_instruction', 'model_gqa', 'model_vqa_cc_instruction', 'model_vizwiz',
    'model_caption', 'model_ocr_vqa', 'model_vqa_cc_instruction')))
INS_TYPES = dict(zip(DATASETS, (0, 1, 2, 3, 4, 5, 1, 2, 1, 6)))
SCORERS = dict(zip(DATASETS, ('eval_science_qa.py', 'eval_textvqa.py', 'eval_flickr30k_cider.py',
    'eval_ImagetNet.py', 'eval_gqa.py', 'eval_vqav2.py', 'eval_vizwiz.py',
    'eval_textcaps_cider.py', 'eval_ocrvqa.py', 'eval_ImagetNet.py')))
SOURCE_PIN = 'ba50e074f7468e18f0e6d512360acebe8e213424'
DATA_PIN = '8acf4f538c372af7193e296d05ce37bb46eb6968'
MINILM_PIN = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size}


def verify(item):
    require(sha256(item['path']) == item['sha256'], 'changed evidence: ' + item['path'])
    return Path(item['path'])


def run_id(mode, method):
    return f'C-{mode.upper()}-{method.upper()}'


def run_root(work, mode, method, scope='full'):
    return work / 'c' / ('smokes' if scope == 'smoke' else 'runs') / run_id(mode, method)


def stage_name(stage, shot=None):
    return f'branch-fs{shot}' if shot else f'stage-{stage:02d}-{TASKS[stage - 1]}'


def checkpoint(root, stage, method, shot=None):
    return root / stage_name(stage, shot) / ('llava-1.5-7b-ours' if method == 'ours' else 'llava-1.5-7b-lora')


def annotation(work, mode, dataset, train=False, shot=None):
    name = f'train_{shot}shot' if shot else ('train' if train else SPLITS[dataset])
    return work / 'data/smolora' / f'Instructions_{mode.title()}' / dataset / (name + '.json')


def assets_gate(work, mode, dataset, train=False, shot=None):
    path = annotation(work, mode, dataset, train, shot)
    rows = load(path)
    require(isinstance(rows, list) and len(rows) > 0, 'empty native annotation: ' + str(path))
    missing, imageless = [], 0
    image_root = work / 'data/llava'
    for row in rows:
        image = row.get('image')
        if not image:
            require(dataset == 'ScienceQA', 'unexpected imageless native row')
            imageless += 1
        elif not (image_root / image).is_file():
            missing.append(image)
    require(not missing, f'{dataset} has {len(missing)} missing images; first={missing[:3]}')
    metadata = []
    if not train:
        ids = [row['question_id'] for row in rows]
        require(len(set(ids)) == len(ids), 'native scorer would collapse duplicate question IDs')
        if dataset == 'ScienceQA':
            split = image_root / 'ScienceQA/pid_splits.json'
            problems = image_root / 'ScienceQA/problems.json'
            require(set(load(split)['test']) == set(ids), 'ScienceQA scorer IDs differ from native annotation')
            require(set(ids) <= set(load(problems)), 'ScienceQA scorer problems are incomplete')
            metadata = [evidence(split), evidence(problems)]
        elif dataset == 'TextVQA':
            reference = image_root / 'TextVQA/TextVQA_0.5.1_val.json'
            require({row['question_id'] for row in load(reference)['data']} == set(ids),
                    'TextVQA scorer IDs differ from native annotation')
            metadata = [evidence(reference)]
        elif dataset == 'GQA':
            reference = image_root / 'GQA/testdev_balanced_questions.json'
            require(set(load(reference)) == {str(value) for value in ids},
                    'GQA scorer IDs differ from native annotation')
            metadata = [evidence(reference)]
    return {'annotation': evidence(path), 'rows': len(rows), 'imageless_rows': imageless,
            'missing_images': 0, 'missing_image_policy': 'native_zero_pixels' if imageless else None,
            'image_root': str(image_root), 'annotation_revision': DATA_PIN, 'scorer_metadata': metadata}


def embedding_gate(work, mode):
    # Only locally produced, hash-certified native tensors are unpickled.
    import pickle
    import torch
    path = work / 'c/playground' / f'ins_emb_{mode}.pkl'
    record_path = path.with_suffix('.provenance.json')
    record = load(record_path)
    source = work / 'src/smolora/scripts/SMoLoRA' / ('ins_gen.py' if mode == 'single' else 'ins_gen_multi.py')
    require(record.get('ok') is True and record.get('mode') == mode, 'instruction embeddings not certified')
    require(record['output_sha256'] == sha256(path) and record['source_sha256'] == sha256(source), 'embedding/source hash mismatch')
    require(record['model_revision'] == MINILM_PIN and record.get('argv'), 'missing native embedding provenance')
    model_root = work / 'hf_cache/all-MiniLM-L6-v2'
    require(bool(record['model_files']), 'missing MiniLM file hashes')
    for name, digest in record['model_files'].items():
        require(sha256(model_root / name) == digest, 'MiniLM hash mismatch: ' + name)
    with path.open('rb') as stream:
        tensor = pickle.load(stream)
    require(isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == (7, 384)
            and bool(torch.isfinite(tensor).all()), 'native instruction embedding must be finite 7x384')
    return {'tensor': evidence(path), 'provenance': evidence(record_path), 'source': evidence(source),
            'mode': mode, 'model_revision': MINILM_PIN}


def environment(work):
    result = os.environ.copy()
    result.update(PYTHONPATH=str(work / 'src/smolora') + ':' + str(work / 'repo'),
                  HF_HOME=str(work / 'hf_cache'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  CUDA_HOME='/opt/ohpc/pub/apps/cuda/11.8', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                  MAX_JOBS='16', TORCH_EXTENSIONS_DIR=str(work / 'torch-extensions'),
                  PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')
    result['PATH'] = str(work / 'envs/llava/bin') + ':' + result['CUDA_HOME'] + '/bin:' + result['PATH']
    result['LD_LIBRARY_PATH'] = (str(work / 'envs/llava/lib/python3.10/site-packages/torch/lib') + ':' +
        result['CUDA_HOME'] + '/lib64:' + result.get('LD_LIBRARY_PATH', ''))
    return result


def models(work):
    manifest = work / 'assets-llava.json'
    assets = load(manifest)
    require(assets.get('ok') is True, 'shared LLaVA model assets not certified')
    return {name: Path(assets['models'][name]['path']) for name in ('vicuna', 'clip', 'projector')}


def allocation():
    require(bool(os.environ.get('SLURM_JOB_ID')), 'C computation must run in sbatch')
    require(int(os.environ.get('SLURM_GPUS_ON_NODE', '0')) == 4, 'C requires four allocated GPUs')


def ordered_answers(path):
    return [(row['question_id'], row['text']) for row in
            (json.loads(line) for line in Path(path).read_text().splitlines())]


def finite(value):
    require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value), 'nonfinite metric')
    return value
