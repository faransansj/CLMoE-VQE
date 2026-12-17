"""Bind one Standard warm bank to its native evaluator without running the trainer."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import sys

ROOT = Path(__file__).resolve().parents[3]
OURS = ROOT / 'scripts/yonsei_dc1/ours'
PAPER = ROOT / 'experiments/paper_results'
ART = ROOT / 'artifacts/yonsei-dc1'
WARM = ART / 'improvements-20261120/a'
XO = ART / 'xattn-o-lr1e3-20261127'
PAYLOAD = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
VQA_SRC = Path('/data/midori/ours-vqa-rank16-66666-v1/bundle/source')
RESULTS = ROOT / 'results/rebuttal_experiments'
NAME = {'vqav2': 'A-VQA-STD', 'nextqa': 'A-NQA-STD'}
SIZES = {'vqav2': (10, 23719, 23461), 'nextqa': (8, 5289, 9085)}
POLICY_KEYS = ('g', 'lam', 'tau')
sys.path[:0] = list(map(str, (OURS / 'topk_calib', OURS / 'factorial_a', OURS, OURS.parent)))
from calibrate import DecisionEngine, Grid, RULES
from replay_trace import digest, require, sha


def json_bytes(path):
    return gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()


def read(path):
    return json.loads(json_bytes(path))


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def csv_rows(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def line(f, obj):
    f.write(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')


def rule_values(rule):
    require((rule['rule'], *(rule[k] for k in POLICY_KEYS)) in RULES, 'Not a paper-grid policy')
    return tuple(rule[k] for k in POLICY_KEYS)


def check_device():
    import torch
    import transformers
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    require(socket.gethostname().split('.')[0] == 'user-G5500-V7' and not os.environ.get('SLURM_JOB_ID') and
            pwd.getpwuid(os.geteuid()).pw_name == 'user' and __debug__, 'Run as the ordinary SCLAB3 operator without -O')
    require(re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid) and
            torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA L40S' and
            torch.cuda.is_bf16_supported() and os.environ.get('WORLD_SIZE') == '1' and
            os.environ.get('LOCAL_RANK') == os.environ.get('RANK') == '0', 'One UUID-bound L40S torchrun rank required')
    require(torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Native software versions differ')
    return dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(0), uuid=uuid,
                torch=torch.__version__, transformers=transformers.__version__, python=sys.version)


def stage_file(i, task):
    return f'ours_stage_{i:02d}_{task}.pth'


class Bank:
    def __init__(self, args):
        self.dataset, self.method = ds, method = args.dataset, args.method
        require(args.phase != '4a' or method == 'qv', '4A compares the paper warm Q/V banks')
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.attempt), 'Invalid attempt identifier')
        name = NAME[ds]
        self.out = RESULTS / f'task{args.phase}' / args.attempt / ds / method
        self.device = check_device()
        base = read(WARM / f'readiness-{ds}.json.gz')
        self.selection = base['selection']
        self.tasks = base['tasks']
        count, val_n, test_n = SIZES[ds]
        require(len(self.tasks) == count and all(sum(self.selection[s][t]['all']['count'] for t in self.tasks) == n
                for s, n in [('val', val_n), ('test', test_n)]), 'Paper split sizes differ')
        self.test_ids = {str(q) for t in self.tasks for q in self.selection['test'][t]['all']['ids']}
        require(len(self.test_ids) == test_n, 'Duplicate full test IDs')
        self.paper = next(x for x in read(PAPER/'configs/warm_banks.json') if x['run'] == name)
        if args.paired:
            require(method == 'qv_o', 'Use original 1e-4 Q/V weights for the paper control')
            p = args.paired.resolve(strict=True)
            ready = read(p/'readiness.json'); pp = p/'run/provenance.json'; self.snap = p/'run/snap'
            locked = p/'validation-selection.json'; self.lock_path = locked
            self.lock = read(locked); rule = self.lock['chosen']; require(self.lock['split'] == 'val', 'Expected validation lock')
            prov = read(pp); prov_hash = sha(pp)
            require(prov['gpu'] == 'NVIDIA L40S', 'A prior-priority bank must be L40S-trained')
            summary = read(p/'summary.json')
            require(summary['completed'] and summary['arm'] == method and summary['task'] == ('task2' if ds == 'nextqa' else 'task3')
                    and summary['training_provenance_sha256'] == prov_hash and summary['selection_sha256'] == sha(locked)
                    and summary['eval_hardware']['gpu'] == 'NVIDIA L40S' and self.lock['trace_sha256'] == sha(p/'val-decisions.jsonl.gz'),
                    'Paired training, validation and test receipts must be complete and belong together')
            sources = [Path(ready['code'])]; model = Path(ready['model']); data = Path(ready['datasets'])
            nltk = Path(ready['nltk_data']) if ds == 'nextqa' else None
            require(not any((args.snap, args.datasets, args.model, args.nltk_data)), 'Do not override paired native bindings')
        else:
            require(ds == 'nextqa' or method == 'qv', 'VQAv2 +O requires the finished Task 3 bank')
            if method == 'qv':
                ready = base; pp = ROOT/self.paper['provenance']; self.snap = pp.parent/'snap'
                proof = self.paper['provenance_sha256']; rule = self.paper['val_rule']; self.lock_path = ROOT/self.paper['calibration']
                self.lock = None
                require(sha(self.lock_path) == self.paper['calibration_sha256'] and read(self.lock_path)['val']['chosen'] == rule,
                        'Archived Q/V validation lock differs')
            else:
                ready = read(XO/'readiness-nextqa.json'); pp = XO/'runs/A-NQA-STD/provenance.json'; self.snap = pp.parent/'snap'
                ev = XO/'evaluation/result-2985411'; receipt = read(ev/'evaluation.json'); self.lock_path = ev/'validation-selection.json'
                require(receipt['complete'] and sha(self.lock_path) == receipt['selection_sha256'], 'Wrong +O validation lock')
                self.lock = read(self.lock_path); rule = self.lock['chosen']; proof = receipt['provenance_sha256']
                require(self.lock['split'] == 'val' and rule == receipt['selection'], 'Test selection is not allowed')
            raw = json_bytes(pp); prov_hash = hashlib.sha256(raw).hexdigest(); require(prov_hash == proof, 'Training provenance changed')
            prov = json.loads(raw)
            if args.snap:
                self.snap = args.snap.resolve(strict=True)
            require(args.datasets and args.model, 'Archived banks require --datasets and --model')
            data, model = args.datasets.resolve(strict=True), args.model.resolve(strict=True)
            sources = [PAYLOAD/'sources/nextqa', VQA_SRC] if ds == 'nextqa' else [VQA_SRC]
            nltk = (args.nltk_data or PAYLOAD/'resources/nltk') if ds == 'nextqa' else None
        self.rule = rule; rule_values(rule)
        self.cfg = cfg = prov['profile']; self.seed = 10 if ds == 'nextqa' else 66666
        self.lr = 0.001 if (ds, method) == ('nextqa', 'qv_o') else 0.0001
        argv = list(prov['native_train_argv'])
        require(prov['ok'] and not prov.get('diagnostic_only') and cfg['dataset'] == ds and cfg['protocol'] == ds+'-standard'
                and cfg['scope'] == 'full' and cfg['mode'] == 'expand' and not cfg['has_composition'] and not cfg['memory']
                and cfg['seed'] == self.seed and cfg['lr'] == self.lr and cfg['tasks'] == self.tasks
                and ('--ours_decoder_cross_o' in argv) == (method == 'qv_o'), 'Wrong method, seed, LR or task order')
        for flag, value in [('ours_rank', 8), ('ours_alpha', 16), ('lr', self.lr), ('seed', self.seed), ('batch_size', 80),
                            ('valid_batch_size', 100), ('epochs', 3), ('warmup_ratio', .1), ('clip_grad_norm', 5)]:
            require(float(argv[argv.index('--'+flag)+1]) == value, f'Wrong native --{flag}')
        require('--fp16' in argv and argv[argv.index('--optim')+1] == 'adamw', 'Expected native AMP/AdamW configuration')
        require(ready['selection'] == base['selection'] and ready['tasks'] == self.tasks and ready['ok'] and
                ready['files_sha256'] == prov['source_files_sha256'] and
                ready['model_files_sha256'] == prov['model_files_sha256'] == base['model_files_sha256'], 'Training inputs differ')
        self.checkpoints = {Path(c['path']).name: c['sha256'] for c in prov['checkpoint_writes']}
        indices = range(count) if args.phase == '4a' else [count-1]
        for i in indices:
            f = stage_file(i, self.tasks[i]); require((self.snap/f).is_file(), f'Missing trained weights: {self.snap/f} ({self.checkpoints[f]})')
            if not args.paired and method == 'qv':
                published, = [h['sha256'] for h in self.paper['checkpoint_hashes'] if Path(h['path']).name == f]
                require(published == self.checkpoints[f], 'Wrong archived checkpoint')
        final_sha = self.checkpoints[stage_file(count-1, self.tasks[-1])]
        if self.lock:
            require(self.lock['checkpoint_sha256'] == final_sha, 'Validation lock is for a different final bank')
        self.out.mkdir(parents=True, exist_ok=False)
        native = self.out/'native'; native.mkdir()
        for rel, h in ready['files_sha256'].items():
            src = next((p/rel for p in sources if (p/rel).is_file() and sha(p/rel) == h), None)
            require(src is not None, 'Missing training source with required hash: '+rel+' '+h)
            dest = native/rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dest)
        for rel, h in ready['model_files_sha256'].items():
            require(sha(model/rel) == h, 'Frozen backbone differs: '+rel)
        (native/'models').mkdir(exist_ok=True); (native/'models/t5-base').symlink_to(model.resolve(strict=True))
        (native/'datasets').symlink_to(data.resolve(strict=True))
        # Compare actual logical data consumed by native readers, not migration-path strings or mtimes.
        for old, entry in base['inputs'].items():
            if '/datasets/' in old:
                path = data/old.split('/datasets/', 1)[1]
            elif '/nltk_data/' in old and nltk is not None:
                path = nltk/old.split('/nltk_data/', 1)[1]
            else:
                continue  # input archives are not consumed by native loaders
            require(path.stat().st_size == entry['size'] and sha(path) == entry['sha256'], 'Data identity differs: '+str(path))
        self.test_ref_videos = set(read(data/'nextqa/add_reference_answer_test.json')) if ds == 'nextqa' else set()
        self.ready = dict(ready, code=str(native), datasets=str(data), model=str(model))
        if nltk is not None:
            self.ready['nltk_data'] = str(nltk.resolve(strict=True))
            import nltk as nltk_module
            nltk_module.data.path[:] = [self.ready['nltk_data'], str(native/'VL-T5/nextqa/nltk_data')]
        argv[argv.index('--output')+1] = str(self.out/'scratch-snap')
        import torch
        original_amp = torch.cuda.amp.autocast
        torch.cuda.amp.autocast = lambda *a, **kw: original_amp(*a, **{**kw, 'dtype':torch.bfloat16})
        from reload_ours_vlt5 import build_evaluator
        self.trainer = t = build_evaluator(self.ready, dict(prov, native_train_argv=argv), self.out)
        self.gen = t.model.generation_config.to_dict()
        require(self.gen == self.paper['generation'] and self.gen['num_beams'] == 1 and not self.gen['do_sample'] and
                not t.model.training and not t.model.config.classifier and not t.is_composition, 'Inference configuration differs')
        targets = set(t.bank.projections); outs = {f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)}
        require(len(targets) == (84 if method == 'qv_o' else 72) and {p for p in targets if not p.endswith(('.q','.v'))} ==
                (outs if method == 'qv_o' else set()), 'Wrong attached adapters')
        self.engine = DecisionEngine(self.gen)
        self.meta = dict(dataset=ds, method=method, training_gpu=prov['gpu'], device=self.device, seed=self.seed, learning_rate=self.lr,
                         provenance=str(pp), provenance_sha256=prov_hash, profile=cfg, native_argv=prov['native_train_argv'],
                         selection_lock=str(self.lock_path), selection_sha256=sha(self.lock_path), source_rule=self.rule,
                         generation=self.gen, scorer=('native VQA annotator soft score' if ds == 'vqav2' else
                         'native NExT-QA WUPS for all eight types, including DC/DB; not exact match'), tasks=self.tasks,
                         source_files_sha256=ready['files_sha256'], backbone_sha256=ready['model_files_sha256'],
                         driver_sha256={p.name:sha(p) for p in [*Path(__file__).parent.glob('*.py'), OURS/'factorial_a/decode.py',
                         OURS/'topk_calib/calibrate.py', PAPER/'efficiency_measure.py']})
        save(self.out/'inputs.json', self.meta)

    def load(self, stage):
        file = stage_file(stage, self.tasks[stage]); path = self.snap/file
        require(sha(path) == self.checkpoints[file], 'Changed stage weights: '+str(path))
        meta = self.trainer.load_stage(path)
        require(meta['idx'] == stage and meta['rank'] == 8 and meta['alpha'] == 16 and meta['seed'] == self.seed and
                meta['task_list'] == self.tasks and self.trainer.bank.num_experts == stage+1, 'Stage reconstruction differs')
        return self.checkpoints[file]

    def loaders(self, stage, split):
        for task in self.tasks[:stage+1]:
            loader = self.trainer._loader(task, split, grouped=False)
            require(loader.batch_size == 100 and not getattr(loader.sampler, 'shuffle', False) and
                    len(loader.dataset) == self.selection[split][task]['all']['count'], 'Wrong native batch/order/population')
            yield task, loader

    def check_ids(self, ids, task, split):
        text = list(map(str, ids)); expected = self.selection[split][task]['all']
        require(len(ids) == len(set(text)) == expected['count'] and expected['ids_sha256'] in (digest(ids), digest(text)),
                f'Wrong native ordered IDs: {split}/{task}')
        if split == 'val':
            require(self.test_ids.isdisjoint(text), 'Validation/test question overlap')
            if self.dataset == 'nextqa':
                require(self.test_ref_videos.isdisjoint(q.split('_')[0] for q in text), 'Test reference would enter validation scorer')


def inputs(batch):
    return {k:batch[k] for k in ('input_ids', 'boxes', 'vis_feats')}


def score(loader, answers):
    require(len(answers) == len(loader.dataset), 'Incomplete native predictions')
    value = float(loader.evaluator.evaluate_raw(answers)['overall'])
    require(math.isfinite(value), 'Nonfinite native score')
    return value
