"""Load SHA-pinned upstream programs. Only named platform bindings and observers differ."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from science_controls import digest, tensor_bytes

NAME = 'A-VQA-STD'
TOOLS = ('run_ours_vlt5', 'reload_ours_vlt5', 'summarize_ours_vlt5', 'ours_protocol')
PINS = {
    'references.json': 'd3b522ec832526b9bb5d495f0817dece5a6d4bbcf5708089e5833363b95918e2',
    'rank8-bank.json': '778712db17e16e3e2aec6e26d96c840b982f2fb7825335281d825d20d590e917',
    'readiness-vqav2.json': '26b47bdfa7cb992a9f52b2361654c598a13ac57a9b4f106b3e5fa5290b70bcd1',
    'runtime/contract.py': '74c52ef821aab18f17a3c720d89a5a1a57766450948872f25d0d96979a39fefb',
    'runtime/train.py': '692108d782a7b7ee59efc8134ec10d59a6d4ff2fdcb471b3f924acbc3e2b0545',
    'runtime/previous_qv_r16.py': 'c63057ad9725cc173d752d4c50d64de1cbb21a10c903ddbc127a63bf8f12889f',
    'runtime/calibrated.py': '73f52ae58846e72e2d0ee948a984514787004255f80c9d478254b91dd7014119',
    'controls/r16-initialization.json': 'ec94a84ebeab59ee887f1a0068cde182c8a886193ef0aacd540703b0103853f6',
}


def get(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def emit(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity():
    return dict(backend='sclab3-direct-torchrun', hostname=os.uname().nodename, pid=os.getpid(),
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])


def require_device():
    import torch
    require(not os.environ.get('SLURM_JOB_ID') and
            re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', os.environ.get('CUDA_VISIBLE_DEVICES', '')) and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported() and
            torch.cuda.get_device_name(0) == 'NVIDIA L40S', 'Expected a single UUID-bound, BF16-capable SCLAB3 L40S')


class Runtime:
    def __init__(self, bundle, root):
        self.bundle, self.root = bundle, root
        self.source = root / 'native'
        self.ready_path = bundle / 'readiness-vqav2.json'
        self.tools = bundle / 'tools/ours'
        self.runtime = bundle / 'runtime'
        self.cal = bundle / 'calibration-code'
        for name, wanted in PINS.items():
            require(sha(bundle / name) == wanted, 'Wrong archived source: ' + name)
        self.ref = get(bundle / 'references.json')
        self.old = self.ref['rank8']
        self.ready = get(self.ready_path)
        self.ready.update(code=str(self.source), datasets=str(self.source / 'datasets'), model=str(self.source / 'models/t5-base'))
        require(self.ready['ok'] and self.ready['dataset'] == 'vqav2' and self.ready['kind'] == 'ours-vlt5-readiness' and
                self.ready['files_sha256'] == self.old['source_files_sha256'] and
                self.ready['model_files_sha256'] == self.old['model_files_sha256'], 'Historical input identities differ')
        self.edits = {}
        tools = self.old['runtime_tools_sha256']
        for path in (bundle / 'tools').rglob('*.py'):
            name = path.relative_to(bundle / 'tools').as_posix()
            require(sha(path) == tools[name], 'Wrong native tool: ' + name)
        require({p.name for p in self.cal.glob('*.py')} == set(self.old['calibration_code']), 'Wrong calibration code set')
        for path in self.cal.glob('*.py'):
            require(sha(path) == self.old['calibration_code'][path.name], 'Wrong calibration module: ' + path.name)
        sys.path[:0] = list(map(str, (self.runtime, self.cal, self.tools, self.tools.parent, self.source)))

    def load(self, name, path, edits=(), **bindings):
        text = path.read_text()
        for before, after, count in edits:
            require(text.count(before) == count, 'Adapter anchor changed: ' + str(path) + ' / ' + before)
            text = text.replace(before, after)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        module.__dict__.update(bindings)
        exec(compile(text, str(path), 'exec', dont_inherit=True, optimize=0), module.__dict__)
        self.edits[str(path.relative_to(self.bundle))] = dict(original=sha(path), executed=hashlib.sha256(text.encode()).hexdigest())
        return module

    def prepare(self):
        require(__debug__ and not sys.flags.optimize, 'Upstream scientific checks require Python without -O')
        contract = self.load('contract', self.runtime/'contract.py')
        contract.TOOLS, contract.READY = self.tools, self.ready_path
        self.tasks = contract.TASKS
        require(self.old['profile']['tasks'] == self.ready['tasks'] == self.tasks, 'Wrong task order')
        self.load('run_scot_initialization_control', self.tools.parent / 'run_scot_initialization_control.py',
                  [('require(os.environ.get("SLURM_JOB_ID"), "Must run inside a SLURM allocation")', '_require_device()', 1)], _require_device=require_device)
        import ours_protocol
        def portable_readiness(path):
            require(Path(path).resolve(strict=True) == self.ready_path, 'Unexpected readiness request')
            return self.ready
        # The original authenticates /scratch2 paths only. The controller has bound the
        # exact archived source, backbone, populations and data onto this private workspace.
        ours_protocol.authenticate_readiness = portable_readiness
        self.runner = self.load('run_ours_vlt5', self.tools / 'run_ours_vlt5.py',
                                [('"slurm_job_id": os.environ["SLURM_JOB_ID"]', '"execution": _identity()', 2)], _identity=identity)
        self.reload = self.load('reload_ours_vlt5', self.tools/'reload_ours_vlt5.py')
        self.summary = self.load('summarize_ours_vlt5', self.tools/'summarize_ours_vlt5.py',
                                 [('repo = Path(__file__).resolve().parents[3]', 'repo = _source', 1)], _source=self.source)
        self.train = self.load('rank16_train', self.runtime/'train.py', [
            ("get(root / 'references.json')", "get(_bundle / 'references.json')", 1),
            ("torch.cuda.get_device_name(0) == baseline['gpu']", "torch.cuda.get_device_name(0) == 'NVIDIA L40S'", 1),
            ('add = bank.add_expert', 'evidence = _observer(trainer, out)\n            add = bank.add_expert', 1),
            ('return idx', 'evidence.expanded(idx)\n                return idx', 1),
            ('by_loader[id(ld)] = (task, group)', 'evidence.loader(task, group, ld)\n                        by_loader[id(ld)] = (task, group)', 1),
            ("epochs[key()]['updates'] += 1", "epochs[key()]['updates'] += 1\n                    evidence.updated(optim, key(), epochs[key()])", 1),
            ("ids = list(map(str,batch['question_ids']))", "evidence.batch(k, batch)\n                ids = list(map(str,batch['question_ids']))", 1),
            ("assert list(observed) == first['group_epoch_order'] and observed == first['epochs'], 'First-task training stream differs'", 'evidence.first_stream(observed, first)', 1),
            ("assert all(fingerprint(result[k]) == digest for k,digest in first['validation_observables'].items()), 'First-task validation differs'", 'evidence.first_validation(result, first)', 1),
        ], _observer=lambda trainer,out: TrainingEvidence(self, trainer, out), _bundle=self.bundle)
        self.load('run_bank', self.cal/'run_bank.py', [("sys.path.insert(0, str(TOOLS))", "sys.path.insert(0, str(_tools))", 1)], _tools=self.tools)
        self.load('collect', self.cal/'collect.py', [("sys.path.insert(0, str(OLD))", "sys.path.insert(0, str(_source))", 1)], _source=self.source)
        self.calibrated = self.load('rank16_calibrated', self.runtime/'calibrated.py', [
            ("get(root/'references.json')", "get(_bundle/'references.json')", 1),
            ("pkg = root/'calibration-code'", "pkg = _bundle/'calibration-code'", 1),
            ("original_bank = root/'rank8-bank.json'", "original_bank = _bundle/'rank8-bank.json'", 1),
            ("job=os.environ['SLURM_JOB_ID']", "execution=_identity()", 1),
            ("engine = DecisionEngine(gen)", "assert gen == get(original_bank)['generation_config'], 'Generation configuration changed'\n    engine = DecisionEngine(gen)", 1),
        ], _bundle=self.bundle, _identity=identity)
        profile = ours_protocol.ours_config(self.ready, 'vqav2-standard', None, 'full', .0001, 'expand', 'both')
        require(profile == self.old['profile'], 'Historical native profile changed')
        expected_args = self.old['native_train_argv'][1:].copy()
        snap = self.root / 'runs' / NAME / 'snap'
        expected_args[expected_args.index('--output')+1] = str(snap)
        require(expected_args == ours_protocol.ours_flags(profile, snap), 'Historical native argv changed')
        for flag,value in [('--ours_rank','16'),('--ours_alpha','32')]:
            expected_args[expected_args.index(flag)+1] = value
        self.flags = expected_args


class TrainingEvidence:
    def __init__(self, runtime, trainer, out):
        self.rt, self.trainer, self.out = runtime, trainer, out
        self.init = get(runtime.bundle / 'controls/r16-initialization.json')
        self.model_initial = {n:tensor_bytes(t) for n,t in trainer.model.state_dict().items()}
        self.first_update = True
        self.epoch = None

    def expanded(self, stage):
        import torch
        if stage:
            return
        bank = self.trainer.bank
        state = dict(pretrained_and_task_initial_state=self.model_initial,
                     visual_expert={n:tensor_bytes(t) for n,t in bank.modules.state_dict().items()},
                     common_factors={}, extra_factors={},
                     post_init_global_rng={'cpu': tensor_bytes(torch.get_rng_state()), 'cuda': tensor_bytes(torch.cuda.get_rng_state())})
        for name,p in bank.projections.items():
            assert name.endswith(('.q','.v')) and (p.rank,p.alpha) == (16,32) and not torch.count_nonzero(p.B[0])
            state['common_factors'][name] = [tensor_bytes(p.A[0][:8]), tensor_bytes(p.B[0][:,:8])]
            state['extra_factors'][name] = tensor_bytes(p.A[0][8:])
        require(set(state) == set(self.init) and len(state['common_factors']) == 72, 'First-stage initialization inventory differs')
        for k,values in state.items():
            require(values.keys() == self.init[k].keys(), 'Initial parameter keys differ: ' + k)
        # A different GPU can partition CUDA RNG kernels differently. Record exact values
        # without silently substituting a previous checkpoint. CPU RNG is platform-independent.
        require(state['post_init_global_rng']['cpu'] == self.init['post_init_global_rng']['cpu'], 'Paired CPU RNG differs')
        emit(self.out/'initialization.json', dict(observed=state, equals_3090={k:v == self.init[k] for k,v in state.items()}))

    def loader(self, task, group, loader):
        import torch
        sampler = loader.sampler
        assert type(sampler) is torch.utils.data.DistributedSampler and sampler.num_replicas == 1 and sampler.rank == sampler.seed == 0
        assert sampler.shuffle and not sampler.drop_last and loader.batch_size == 80 and not loader.drop_last and loader.num_workers == 4
        ids = [r['question_id'] for r in loader.dataset.data]
        assert digest(ids) == self.rt.ready['selection']['train'][task]['groups'][group]['ids_sha256']

    def batch(self, key, batch):
        # DistributedSampler constructs its own private generator from seed+epoch;
        # independently iterating indices does not consume any training RNG.
        import torch
        loader = self.trainer.train_loader_cate
        if key != self.epoch:
            if self.epoch is not None:
                assert next(self.indices, None) is None
            self.epoch = key
            self.indices = iter(loader.batch_sampler)
        actual = list(map(str, batch['question_ids']))
        assert actual == [str(loader.dataset.data[i]['question_id']) for i in next(self.indices)]
        for field in ('target_ids','scores'):
            assert torch.is_tensor(batch[field]) and batch[field].size(0) == len(actual)

    def updated(self, optim, key, row):
        if self.first_update:
            import torch
            torch.cuda.synchronize()
            steps = {int(s['step']) for s in optim.state.values() if 'step' in s}
            require(steps == {1} and row['updates'] == 1, 'Optimizer did not advance its state')
            emit(self.rt.root/'first-optimizer-step.json', dict(optimizer_step_confirmed=True, task_group_epoch=key,
                 batch=row['batches'], rows=row['rows'], optimizer=type(optim).__name__, state_steps=sorted(steps), execution=identity()))
            self.first_update = False

    def first_stream(self, actual, first):
        assert list(actual) == first['group_epoch_order']
        for k,row in actual.items():
            reference = first['epochs'][k]
            assert set(row) == set(reference) and all(row[k] == v for k,v in reference.items() if k != 'updates'), 'First-task ordered batches or sampled targets differ'

    def first_validation(self, result, first):
        observed = {k:digest(result[k]) for k in first['validation_observables']}
        same = {k:v == first['validation_observables'][k] for k,v in observed.items()}
        assert same['question_ids']
        emit(self.out/'first-validation.json', dict(digests=observed, equals_3090=same,
             scores=result['scores'], questions=sum(len(v) for v in result['question_ids'].values())))
