"""Replay a certified final D checkpoint and evaluate the preregistered adaptive top-2 rule."""
import argparse
import hashlib
import importlib.metadata
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from top2_evidence import RULE, canonical_native, load, paired_counts, require, save, sha
from trainer import _set_random, _set_device
from utils.data_manager import DataManager
from ours_sema.learner import Learner


@torch.no_grad()
def predict(learner, images):
    """Inputs are pixels only: no indices, paths, labels, or known tasks."""
    router = learner.router
    x = router._features(learner.router_features(images))
    ridge = (x - router.center.to(x.device)) @ router.weight.to(x.device)
    ridge += router.prior.to(x.device)
    require(torch.isfinite(ridge).all().item(), 'Nonfinite ridge scores')
    first = ridge.argmax(dim=1)
    s1 = ridge.gather(1, first[:, None]).flatten()
    ridge.scatter_(1, first[:, None], -float('inf'))
    s2, second = ridge.max(dim=1)  # First index at ties, after excluding native argmax.

    def local_logits(ids, expert):
        learner.bank.set_active(expert)
        logits = learner.bank.modules['heads'][expert](learner._network(images.index_select(0, ids)))
        require(torch.isfinite(logits).all().item(), 'Nonfinite expert logits')
        return logits

    # Identical input groups, float type, global buffer and topk as the native
    # evaluation. In particular, do not regroup the native head by confidence.
    native = images.new_full((len(images), learner._total_classes), -float('inf'))
    best1 = torch.empty_like(s1)
    for expert in first.unique().tolist():
        ids = (first == expert).nonzero(as_tuple=True)[0]
        logits = local_logits(ids, expert)
        lo, hi = learner.boundaries[expert:expert + 2]
        native[ids, lo:hi] = logits
        best1[ids] = s1[ids] + F.log_softmax(logits, dim=1).max(dim=1).values
    values, native_topk = native.topk(min(learner.topk, learner._total_classes), dim=1)
    native_topk = native_topk.masked_fill(~torch.isfinite(values), -1)
    native_topk = F.pad(native_topk, (0, learner.topk - native_topk.shape[1]), value=-1)
    need = s2 > best1  # Since log p(class|expert) <= 0, skipping is exact.
    best2 = torch.full_like(s2, float('nan'))
    runner_class = torch.full_like(second, -1)
    for expert in second[need].unique().tolist():
        ids = ((second == expert) & need).nonzero(as_tuple=True)[0]
        logits = local_logits(ids, expert)
        v, j = F.log_softmax(logits, dim=1).max(dim=1)
        best2[ids] = s2[ids] + v
        runner_class[ids] = learner.boundaries[expert] + j
    switched = need & (best2 > best1)
    return {k:v.cpu().numpy() for k,v in dict(predictions=native_topk, experts=first, runner_up=second, first_ridge=s1, second_ridge=s2, first_joint=best1, second_joint=best2, second_class=runner_class, second_evaluated=need, switched=switched, top2_class=torch.where(switched, runner_class, native_topk[:, 0])).items()}


def evaluate(root, index, dest):
    prereg = root / 'preregistration.json'
    plan = load(prereg)
    require(plan['rule'] == RULE, 'Unregistered rule')
    spec = plan['rows'][index]
    run = Path(spec['run_dir'])
    dest.mkdir(parents=True, exist_ok=False)
    require(sha(plan['manifest']) == plan['manifest_sha256'], 'Frozen source manifest changed')
    for name, digest in spec['files'].items():
        require(sha(run / name) == digest, f'Historical {name} changed')
    checkpoint = Path(spec['checkpoint'])
    require(sha(checkpoint) == spec['checkpoint_sha256'], 'Checkpoint changed')
    provenance = load(run / 'provenance.json')
    identity = provenance['identity']
    require(provenance['ok'] and provenance['manifest_sha256'] == plan['manifest_sha256'], 'Invalid baseline provenance')
    source, repo = map(Path, provenance['offline_environment']['PYTHONPATH'].split(os.pathsep))
    for base, names in ((source, identity['source_files']), (repo, identity['overlay_files'])):
        for name, digest in names.items():
            if name.endswith('.py'):
                require(sha(base / name) == digest, f'Native source changed: {name}')
    for module, path in [('trainer', source / 'trainer.py'), ('utils.data_manager', source / 'utils/data_manager.py'), ('ours_sema.learner', repo / 'ours_sema/learner.py'), ('ours_core.router', repo / 'ours_core/router.py')]:
        require(Path(sys.modules[module].__file__).resolve() == path.resolve(), f'Wrong module: {module}')
    versions = {k:importlib.metadata.version(k) for k in identity['package_versions']}
    require(versions == identity['package_versions'] and sys.executable == identity['python_executable'], 'Environment mismatch')
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == identity['gpu']['name'], 'Different or unavailable GPU')
    args = load(run / 'config.json')
    require(args['seed'] == [spec['seed']] and args['model_name'] == 'ours' and args['device'] == ['0'] and args['prefix'] == spec['run_id'] and args['run_dir'] == str(run), 'Unexpected native config')
    args['seed'], args['device'] = spec['seed'], [0]
    _set_random(args['seed'])
    _set_device(args)
    manager = DataManager(args['dataset'], args['shuffle'], args['seed'], args['init_cls'], args['increment'], args)
    args['nb_classes'], args['nb_tasks'] = manager.nb_classes, manager.nb_tasks
    learner = Learner.from_checkpoint(args, checkpoint, manager)
    require(learner._cur_task + 1 == manager.nb_tasks == spec['tasks'] and learner._total_classes == manager.nb_classes == spec['classes'], 'Not full final checkpoint')
    require(not any(p.requires_grad for p in learner._network.parameters()), 'Backbone/bank not frozen')
    dataset = learner.test_loader.dataset
    data_root = Path(identity['dataset']['path'])
    paths = [str(Path(p).relative_to(data_root)) for p in dataset.images]
    source_files = identity['dataset']['files']
    require(len(paths) == spec['n'] == identity['dataset']['images']['test'] and len(set(paths)) == len(paths) and set(paths) == {k for k in source_files if k.startswith('test/')}, 'Test split inventory mismatch')
    ordered = hashlib.sha256()
    for p in paths:
        digest = sha(data_root / p)
        require(source_files[p]['sha256'] == digest, f'Test image changed: {p}')
        ordered.update(p.encode() + b'\0' + bytes.fromhex(digest))
    batches = defaultdict(list)
    for idx, images, target in learner.test_loader:
        prediction = predict(learner, images.to(learner._device))
        for k, v in prediction.items():
            batches[k].append(v)
        # Targets and sample IDs are collected only after prediction, for metrics and parity.
        batches['indices'].append(idx.numpy())
        batches['targets'].append(target.numpy())
    a = {k:np.concatenate(parts) for k,parts in batches.items()}
    a['test_paths'] = np.asarray(paths)
    arrays = dest / 'predictions.npz'
    with arrays.open('xb') as f:
        np.savez_compressed(f, **a)
    native_hash = canonical_native(a)
    diff = {}
    with np.load(run / 'reload_predictions.npz', allow_pickle=False) as expected:
        require(canonical_native(expected) == spec['native_prediction_sha256'], 'Archived native reference inconsistent')
        for name in expected.files:
            v = a[name]
            require(expected[name].shape == v.shape, f'{name} shape mismatch')
            changed = np.flatnonzero((expected[name] != v).reshape(len(v), -1).any(1))
            if len(changed):
                diff[name] = dict(n=len(changed), first_indices=changed[:32].tolist())
    reload = load(run / 'reload.json')
    import json
    stage = json.loads((run / 'stage_metrics.jsonl').read_text().splitlines()[-1])
    parity = not diff and native_hash == spec['native_prediction_sha256'] == stage['prediction_sha256'] == reload['prediction_sha256'] and np.array_equal(a['indices'], np.arange(spec['n'])) and stage['evaluation_count'] == reload['evaluation_count'] == spec['n'] and stage['cnn_accy'] == reload['cnn_accy'] and reload['reload_exact']
    meta = dict(run_id=spec['run_id'], seed=spec['seed'], setting=spec['setting'], slurm_job=os.environ['SLURM_JOB_ID'], node=platform.node(), gpu=torch.cuda.get_device_name(0), torch_cuda=torch.version.cuda, versions=versions, batch_size=args['batch_size'], boundaries=learner.boundaries, class_order=learner.class_order, test_transform=str(dataset.trsf), ordered_test_image_sha256=ordered.hexdigest(), certified_sources=spec['files'], checkpoint_sha256=spec['checkpoint_sha256'], base_state_sha256=learner.base_identity['state_sha256'], arrays_sha256=sha(arrays), native_prediction_sha256=native_hash, preregistration_sha256=sha(prereg), evaluator_sha256=sha(__file__), parity_exact=bool(parity), parity_diff=diff)
    if not parity:
        save(dest / 'parity_failure.json', meta)
        raise RuntimeError(f'Native parity failed: {diff}; ordered hashes {native_hash} vs {spec["native_prediction_sha256"]}')
    counts = paired_counts(a, learner.boundaries)
    require(round(100*counts['correct_native']/counts['n'], 2) == spec['native_reported_micro'], 'Wrong native final micro')
    save(dest / 'result.json', dict(meta, **counts))
    print(spec['run_id'], counts, 'parity_exact', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('index', type=int, choices=range(10))
    cli.add_argument('--dest', type=Path, help='Exclusive recovery attempt directory; never overwrite a run.')
    opts = cli.parse_args()
    run_id = load(opts.root / 'preregistration.json')['rows'][opts.index]['run_id']
    evaluate(opts.root, opts.index, opts.dest or opts.root / 'results' / run_id)
