"""Read-only original ER inputs; site changes are isolated from the optimization loop."""
import gzip
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / 'experiments/paper_results/baselines/train.py'
SOURCE_SHA = '17549d385b4c4af6ee6c82dd871765ed3c92f66cc0c0e91269d79b9bf4c2bd53'
READY = ROOT / 'artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/er/readiness-nextqa.json.gz'
READY_SHA = '6ef9990fb11151136e8ddecc1d8eeb7c96aa9212b9af3b4f0eda4446955cac42'
ARCHIVE = ROOT / 'experiments/paper_results/logs/baseline_archive/paper-baselines-20261123.Jp3xMl/runs'
BASELINES = ROOT / 'artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json'
FOLDS = ('G0', 'G1', 'G2', 'G3', 'G4')
TASKS = 'CW TN TC DL DB DC DO CH'.split()
SCOPE = '1B_er_comp'
ORIGINAL = dict(zip(FOLDS, ('bc450a626103c8f4a3693293384e1c08fb07da5bbb317dc45a9fdad845a1b849',
    '9bf29c07f8feaaf1240a42e1b6b74744868c523e11d7671a6045a35a393e96ef',
    '79b22caeb10001b046ef3b35371ca3db67af2a7af812532470e17173e1167f3c',
    'ece523a86c14c3541bce937a11c8ed92b3e5aad7ac3edde57c470485014cfdc8',
    'e6a8c663b1f0b0d5ccfb69736f4e4c61a58518c07ce26333f979ec9bf69b9322')))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(path.read_bytes())


def historical(fold):
    folder = ARCHIVE / ('ER-nextqa-' + fold)
    path = folder / 'complete.json'
    need(sha(path) == ORIGINAL[fold], f'{fold}: original ER record changed')
    doc = read(path)
    need(sha(folder/'setup.json') == doc['setup_sha256'], 'Original setup digest differs')
    return folder, doc, read(folder/'setup.json')


def readiness():
    b = gzip.decompress(READY.read_bytes())
    need(hashlib.sha256(b).hexdigest() == READY_SHA, 'Not the original ER readiness')
    return json.loads(b)


def stage_ready(out):
    import torch
    from importlib.metadata import distributions
    assets = Path(os.environ['ER_ASSETS']).resolve(strict=True)
    old_dir, old, setup = historical(out.name)
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported() and
         torch.cuda.get_device_name(0) == 'NVIDIA L40S', 'One L40S required')
    need([os.environ.get(k) for k in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK')] == ['1','0','0'], 'Require single-rank torchrun')
    env = sorted(f"{p.metadata['Name']}=={p.version}" for p in distributions())
    need(env == setup['env_freeze'] and platform.python_version() == setup['python'] and
         Path(sys.executable).resolve() == (assets/'python/bin/python3.10').resolve(strict=True), 'Changed Python environment')
    ready = readiness()
    code = out/'native'; code.mkdir()
    data, model, nltk = assets/'datasets', assets/'model', assets/'resources/nltk'
    verified = {}
    def check(p, expected):
        need(sha(p) == expected, f'Wrong input bytes: {p}')
        verified[str(p.relative_to(assets))] = expected

    # Include only NextQA native modules, auxiliary files and scorer resources. The ER path
    # imports no Ours model, adapter, calibration or optimization modules.
    for name, expected in ready['files_sha256'].items():
        rel = Path(name)
        if name != 'Question_type_nextqa.py' and not (
                name.startswith('VL-T5/nextqa/') and rel.suffix in {'.py','.zip','.txt'} and
                rel.name not in {'nextqa_ours.py','ours_vlt5.py'}):
            continue
        source = assets/'sources/nextqa'/name; check(source, expected)
        dest = code/rel; dest.parent.mkdir(parents=True, exist_ok=True)
        if rel.suffix == '.py':
            b = source.read_bytes()
            if rel.name == 'nextqa_data.py':
                # Record the evaluator's actual contribution, not a reimplementation or proxy score.
                anchor = b'            score += cur_s\n'
                need(b.count(anchor) == 1, 'Native scorer observer anchor changed')
                b = b.replace(anchor, anchor+b'            self.evalQA[quesId] = float(cur_s)\n')
            dest.write_bytes(b)
        else:
            dest.symlink_to(source)
    for name, expected in ready['model_files_sha256'].items():
        check(model/name, expected)
    for name, spec in ready['inputs'].items():
        original = Path(name)
        for old_root, new_root in ((ready['datasets'], data), (ready['nltk_data'], nltk)):
            if original.is_relative_to(old_root):
                check(new_root/original.relative_to(old_root), spec['sha256'])
                break  # source download archives are not runtime inputs
    (code/'datasets').symlink_to(data); (code/'models').mkdir(); (code/'models/t5-base').symlink_to(model)
    ready.update(code=str(code), datasets=str(data), model=str(model), nltk_data=str(nltk))
    dump(out/'inputs.json', dict(original=ORIGINAL[out.name], readiness_sha256=READY_SHA, verified_sha256=verified,
         instrumented_scorer_sha256=sha(code/'VL-T5/nextqa/nextqa_data.py'),
         trainer_source_sha256=SOURCE_SHA, site_patch_sha256=sha(HERE/'sclab3.patch'), adapter_sha256=sha(Path(__file__)),
         torch=torch.__version__, host=socket.gethostname(), device=torch.cuda.get_device_name(), uuid=os.environ['CUDA_VISIBLE_DEVICES'],
         python=platform.python_version(), env_matches_original=True, parent_1A=read(out/'admission.json')['parent_1A']))
    return ready


def configure_site(ready, out):
    from scot_protocol import configure_nextqa_resources
    import nltk
    code = Path(ready['code']); os.chdir(code)
    sys.path[:0] = [str(code/'VL-T5/nextqa'),str(code)]
    configure_nextqa_resources(ready)
    nltk.data.path[:] = [ready['nltk_data'],str(code/'VL-T5/nextqa/nltk_data')]


def load_native(self, task, split, *, grouped):
    """NExT-QA branch of the paper's shared _loader: native factories and ordered eval."""
    from torch.utils.data.distributed import DistributedSampler
    a = self.args
    make = self.native.get_loader if grouped else self.native.get_loader_test
    result = make(a, [], getattr(self, 'dataset_dset_'+split), split=getattr(a, 'valid' if split=='val' else split),
                  mode=split, batch_size=a.batch_size if split=='train' else self.valid_batch_size,
                  distributed=a.distributed, gpu=a.gpu, workers=a.num_workers,
                  topk=a.train_topk if split=='train' else a.valid_topk, task=task)
    if split != 'train':
        for loader in result.values() if grouped else (result,):
            if isinstance(loader.sampler, DistributedSampler):
                loader.sampler.shuffle = False
    return result


def runtime_report(ready, cfg):
    import torch
    import transformers
    out = Path(ready['code']).parent
    _, old, setup = historical(out.name)
    argv = sys.argv[1:]; expected = setup['argv'].copy()
    expected[expected.index('--output') + 1] = str(out)
    need(cfg == old['profile'] and argv == expected, 'ER args/profile differ beyond output path')
    return dict(profile=cfg, gpu=torch.cuda.get_device_name(), uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                inputs_sha256=sha(out/'inputs.json'), admission_sha256=sha(out/'admission.json'),
                source_sha256=SOURCE_SHA, run_id=out.parent.name, started_at=time.time(), scheduler='none',
                scorer='Native WUPS incl. DC and DB; evalQA records actual cur_s, range 0..1')
