"""Measure final-stage model size and online decoding on pinned Protocol A checkpoints.

Run via efficiency_worker.sbatch on the archived native environment. Timing never
reads the certified predictions; labels/IDs enter only post-prediction parity.
"""
import gzip
from inspect import unwrap
import json
import os
from pathlib import Path
import socket
import sys
import time

import torch

SCRATCH = Path('/scratch2/faransansj')
F = SCRATCH / 'ours-factorial-20261123/a'
C = SCRATCH / 'ours-topk-calib-20261123'
sys.path.insert(0, str(C / 'package'))
from bank_inputs import open_bank
from calibrate import DecisionEngine
from decode import UnusedNativeField, sequence_likelihood
from run_bank import OLD, WARM, authenticate_readiness, build_evaluator, require, require_worker, sha256

NOEXP = {
    'A-VQA-STD': ('summary-2758634.json', 'f5f1a4bb3bdb1be4b9f76ace4115db3e8d0f9cedbdba655fb863529c4f1cbe17'),
    'A-NQA-STD': ('summary-2758430.json', '8a1f706235658d6299d2dcde716e6d2e0671096e5758b99f63e65abf5cc993ab'),
}


def load(p):
    with p.open() as f:
        return json.load(f)


def save(p, data):
    with p.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


class RankedRouter:
    def __init__(self, fitted):
        self.fitted = fitted

    def predict(self, features):
        r = self.fitted
        x = r._features(features)
        scores = (x - r.center.to(x.device)) @ r.weight.to(x.device)
        scores += r.prior.to(x.device)
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        self.order = order.cpu()
        self.values = scores.gather(1, order).cpu()
        return order[:, 0]


@torch.no_grad()
def predict(t, inputs, mode, rule):
    from ours_vlt5 import routed_test_step
    # The NExT-QA shim exports only the public interface. Resolve the same
    # native internals as the certified factorial decoder on either backend.
    native = unwrap(routed_test_step).__globals__
    _restore_selection, _slice_batch = native['_restore_selection'], native['_slice_batch']
    batch = dict(inputs, cate_labels=UnusedNativeField(), ques_labels=UnusedNativeField())
    if mode == 'single':
        t.bank.set_active(0)
        return t.model.test_step(batch)['pred_ans'], 0
    if mode == 'hard':
        return routed_test_step(t.model, t.bank, t.router, batch)['pred_ans'], 0
    router = RankedRouter(t.router)
    first = routed_test_step(t.model, t.bank, router, batch)
    e1, e2 = router.order.unbind(1)
    r1, r2 = router.values.unbind(1)
    answers = first['pred_ans']
    n = len(answers)
    bank_mode, active = t.bank.mode, t.bank.active
    tau, lam = rule['tau'], rule['lam']
    possible = torch.ones_like(e1, dtype=torch.bool) if tau is None else (r1 - r2 < tau)
    j1 = r1.clone()
    likelihood = 0 if rule['g'] == 'sum' else 1
    try:
        for expert in e1[possible].unique().tolist():
            idx = torch.where(possible & (e1 == expert))[0]
            t.bank.set_active(expert)
            subset = _slice_batch(batch, idx, n)
            tokens = first['token_ids']
            ll = sequence_likelihood(t.model, subset, tokens.index_select(0, idx.to(tokens.device)))[likelihood]
            j1[idx] += lam * ll
        need = possible & (r2 > j1)
        for expert in e2[need].unique().tolist():
            idx = torch.where(need & (e2 == expert))[0]
            t.bank.set_active(expert)
            subset = _slice_batch(batch, idx, n)
            runner = t.model.test_step(subset)
            ll = sequence_likelihood(t.model, subset, runner['token_ids'])[likelihood]
            switch = r2[idx] + lam * ll > j1[idx]
            for offset in torch.where(switch)[0].tolist():
                answers[int(idx[offset])] = runner['pred_ans'][offset]
    finally:
        _restore_selection(t.bank, bank_mode, active)
    return answers, int(need.sum())


def run(root, name, init):
    require_worker()
    out = root / (name + '-' + init)
    dataset = {'A-VQA-STD': 'vqav2', 'A-NQA-STD': 'nextqa'}[name]
    source = WARM if init == 'warm' else OLD / 'a'
    run_dir = source / 'runs' / (name + ('-NOEXP' if init == 'single' else ''))
    rule, trace, engine = None, None, None
    if init == 'single':
        out.mkdir(parents=True, exist_ok=False)
        summary_path = source / NOEXP[name][0]
        require(sha256(summary_path) == NOEXP[name][1], 'Uncertified no-expansion summary')
    else:
        summary_path = Path(load(F / 'source-pins.json')[name][init]['path'])
    summary = load(summary_path)
    src, = summary['runs']
    require(summary['ok'] and src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged'] and
            Path(src['run']) == run_dir and src['profile']['scope'] == 'full', 'Uncertified run')
    cfg = src['profile']
    tasks = cfg['tasks']
    final = len(tasks) - 1
    checkpoint = run_dir / 'snap' / f'ours_stage_{final:02d}_{tasks[-1]}.pth'
    prov_path = run_dir / 'provenance.json'
    require(sha256(prov_path) == src['provenance_sha256'], 'Training provenance changed')
    prov = load(prov_path)
    require(prov['ok'] and prov['profile'] == cfg and not cfg['memory'], 'Training configuration changed')
    ready_path = source / f'readiness-{dataset}.json'
    if init == 'single':
        ready = authenticate_readiness(ready_path)
        require(cfg['mode'] == 'no_expansion' and ready['files_sha256'] == prov['source_files_sha256'] and
                ready['model_files_sha256'] == prov['model_files_sha256'], 'No-expansion training identity')
        argv = list(prov['native_train_argv']); i = argv.index('--output') + 1
        require(Path(argv[i]) == run_dir / 'snap', 'Original training directory differs')
        argv[i] = str(out / 'scratch-snap')
        amp = torch.cuda.amp.autocast
        torch.cuda.amp.autocast = lambda *a, **kw: amp(*a, **{**kw, 'dtype': torch.bfloat16})
        t = build_evaluator(ready, {**prov, 'native_train_argv': argv}, out)
        wanted, = [d['sha256'] for d in src['checkpoint_hashes'] if d['path'] == str(checkpoint)]
        require(sha256(checkpoint) == wanted and t.load_stage(checkpoint)['idx'] == final and
                t.bank.num_experts == 1, 'Incorrect no-expansion bank')
    else:
        t, ready, bank, pair_sha, bank_sha = open_bank(name, init, F, out)
        cpath = C / 'banks' / name / init / 'calib.json'
        cal = load(cpath)
        require(cal['complete'] and cal['test_bank_sha256'] == bank_sha and cal['pair_sha256'] == pair_sha,
                'Calibration source differs')
        rule = cal['val']['chosen']
        engine = DecisionEngine(bank['generation_config'])
        trace = Path(bank['stages'][-1]['decisions'])
    # Serialize the recovered router alone (not an estimate of file system blocks).
    router_file = out / 'router-state.pt'
    with router_file.open('xb') as f:
        torch.save(t.router.state_dict(), f)
    fitted = (t.router.center, t.router.prior, t.router.weight)
    total_nn = sum(p.numel() for p in t.model.parameters())
    active = sum(p.numel() for p in t.model.parameters() if p.requires_grad)
    stored = sum(t.bank.expert_parameter_count(j) for j in range(t.bank.num_experts))
    require(active == prov['trainable_parameters'] and stored == prov['stored_parameters'] and
            t.router.memory_bytes() == prov['router_memory_bytes'], 'Resource accounting differs')
    report = dict(name=name, init=init, dataset=dataset, profile=cfg, final_stage=final, calibration=rule,
                  worker_sha256=sha256(Path(__file__)), node=socket.gethostname(), job=os.environ['SLURM_JOB_ID'],
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, training_gpu=prov['gpu'],
                  seed=cfg['seed'], checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  checkpoint_file_bytes=checkpoint.stat().st_size, training_job=prov['slurm_job_id'],
                  summary=str(summary_path), summary_sha256=sha256(summary_path),
                  training_provenance=str(prov_path), training_provenance_sha256=sha256(prov_path),
                  model_files_sha256=prov['model_files_sha256'], native_train_argv=prov['native_train_argv'],
                  train_loss_calls=prov['loss_calls'], train_step_mean_s=prov['mean_train_step_seconds'],
                  training_job_resources=src['resources'], training_eval_split=cfg['eval_split'],
                  n_experts=t.bank.num_experts, trainable_parameters=active, stored_expert_parameters=stored,
                  unique_nn_parameters=total_nn, ridge_fit_scalars=sum(x.numel() for x in fitted),
                  feature_tensor_bytes=sum(x.numel()*x.element_size() for x, _ in t.router.memory),
                  feature_memory_logical_bytes=t.router.memory_bytes(), router_serialized_bytes=router_file.stat().st_size,
                  router_serialized_sha256=sha256(router_file), answer_replay_bytes=0,
                  effective_rule_sha256=sha256(cpath) if init == 'warm' else None)
    save(out / 'inventory.json', report)
    hist, = [x['result'] for x in prov['evaluation_rows'] if x['args'] == [final] and x['kwargs'].get('split', 'test') == 'test']
    # Grab the first native batch of every task before benchmarking (fixed by ID, no labels).
    batches = []
    for task in tasks:
        loader = t._loader(task, 'test', grouped=False)
        batch = next(iter(loader))
        ids = list(map(str, batch['question_ids']))
        require(ids == hist['question_ids'][task][:len(ids)], 'Native benchmark order changed')
        inputs = {k: batch[k] for k in ('input_ids', 'boxes', 'vis_feats')}
        batches.append((task, inputs, ids))
    expected = {'single': hist['predictions'], 'hard': hist['predictions'], 'cal': {}}
    expected_calls = {}
    if init == 'warm':
        with gzip.open(trace, 'rt') as f:
            for task, _, records in map(json.loads, f):
                rows = {str(r[0]): r for r in records}
                for q in next(ids for k, _, ids in batches if k == task):
                    _, ans, needed = engine.decide(engine.checked(rows[q]), rule['g'], rule['lam'], rule['tau'])
                    expected['cal'][q] = ans
                    expected_calls[q] = needed
    modes = {'single': ['single'], 'cold': ['hard'], 'warm': ['hard', 'cal']}[init]
    times = {mode: [] for mode in modes}
    for j, (task, batch, ids) in enumerate(batches):
        # Warm every timed shape/mode once; rotate mode order between tasks/repeats.
        for mode in modes:
            predict(t, batch, mode, rule)
        for rep in range(3):
            for mode in modes if (j+rep)%2 == 0 else reversed(modes):
                torch.cuda.synchronize(); start = time.perf_counter()
                answers, runners = predict(t, batch, mode, rule)
                torch.cuda.synchronize(); elapsed = time.perf_counter() - start
                require(answers == [expected[mode][q] for q in ids], f'Native answer mismatch: {task}/{mode}')
                if mode == 'cal':
                    require(runners == sum(expected_calls[q] for q in ids), 'Gated runner count changed')
                times[mode].append(dict(task=task, repetition=rep, n=len(ids), seconds=elapsed, runners=runners))
    save(out / 'latency.json', dict(job=report['job'], checkpoint_sha256=report['checkpoint_sha256'],
                                    gpu=report['gpu'], task_question_ids={t: ids for t, _, ids in batches},
                                    records=times, answers_match=True))
    print('EFFICIENCY_COMPLETE', name, init, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), *sys.argv[2:])
