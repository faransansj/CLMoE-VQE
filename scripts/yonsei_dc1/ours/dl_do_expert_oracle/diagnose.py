"""Offline, final-stage DL/DO VAL diagnosis. Freeze all blind answers before scoring."""
import contextlib
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from collections import Counter

TASKS = ['CW', 'TN', 'TC', 'DL', 'DB', 'DC', 'DO', 'CH']
FOCUS = {'DL': 295, 'DO': 356}
BANK = 'artifacts/yonsei-dc1/xattn-o-lr1e3-20261127'
SOURCE = 'artifacts/sclab3/xattn-o-comp/payload'
PINS = {
    'readiness-nextqa.json': '07b881ad52ece70bd6bab650e7692b8d59ac8c74625294fb090c8dbe64057062',
    'summary-A-NQA-STD.json': '733556a2084701f4807538f5ed06f2077ddcaf3a41ddf38e3d655655ec0fb003',
    'validation-selection.json': 'c893a120b24cd52110d2ad447bf45c5016639eb8b12e624de50fca68d2849ddc',
    'val-decisions.jsonl.gz': '5d6f22134a1f97d79c22d0b08f009d14a229704d708a71fbeb27c9e20b56e4a0',
    'ours_stage_07_CH.pth': 'df8b79874a629254b9b7100319a5437d485226de743e5978194bf6f54a1e0c6b',
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def check(path, expected):
    require(sha(path) == expected, f'Hash mismatch: {path}')


def run(repo, out):
    import torch
    import transformers
    root, payload = repo / BANK, repo / SOURCE
    run = root / 'runs/A-NQA-STD'
    prior = root / 'evaluation/result-2985411'
    ready_path = root / 'readiness-nextqa.json'
    choice_path = prior / 'validation-selection.json'
    trace = prior / 'val-decisions.jsonl.gz'
    ck = run / 'snap/ours_stage_07_CH.pth'
    summary_path = root / 'summary-A-NQA-STD.json'
    for path in (ready_path, summary_path, choice_path, trace, ck):
        check(path, PINS[path.name])
    summary, = read(summary_path)['runs']
    prov_path = run / 'provenance.json'
    check(prov_path, summary['provenance_sha256'])
    prov, ready, choice = read(prov_path), read(ready_path), read(choice_path)
    profile = prov['profile']
    require(summary['ok'] and summary['reload_exact'] and summary['frozen_experts_unchanged'] and
            profile == summary['profile'] and profile['protocol'] == 'nextqa-standard' and
            profile['tasks'] == TASKS and profile['target_profile'] == 'qv-decoder-cross-o-v1' and
            profile['lr'] == .001 and profile['fold'] is None, 'Wrong bank/profile')
    require(choice['checkpoint_sha256'] == PINS[ck.name] and choice['trace_sha256'] == PINS[trace.name] and
            choice['summary_sha256'] == PINS[summary_path.name] and choice['split'] == 'val' and choice['n'] == 5289 and
            choice['chosen']['rule'] == 'sum-0.1-0.2', 'Wrong locked validation rule')
    code = payload / 'sources/nextqa'
    require(prov['source_files_sha256'] == ready['files_sha256'] and prov['model_files_sha256'] == ready['model_files_sha256'],
            'Native source/model mismatch')
    for files, base in ((ready['files_sha256'], code), (ready['model_files_sha256'], code / 'models/t5-base')):
        for name, digest in files.items():
            check(base / name, digest)
    datafiles = {}
    for name in ('val.csv', 'Partition_Q/val_DL.csv', 'Partition_Q/val_DO.csv', 'vid_feat/app_mot_val.h5', 'add_reference_answer_test.json'):
        digest, = [d['sha256'] for k,d in ready['inputs'].items() if k.endswith('/nextqa/' + name)]
        check(code / 'datasets/nextqa' / name, digest)
        datafiles[name] = digest
    tools = repo / 'scripts/yonsei_dc1'
    impl = tools / 'ours'
    sys.path[:0] = list(map(str, [impl / 'topk_calib', impl / 'factorial_a', impl, tools]))
    for line in (root / 'evaluation/certified-code.sha256').read_text().splitlines():
        digest, name = line.split()
        if name in ('decode.py', 'replay_trace.py', 'calibrate.py'):
            check(next(p / name for p in (impl / 'topk_calib', impl / 'factorial_a') if (p / name).exists()), digest)
    from reload_ours_vlt5 import build_evaluator
    from scot_protocol import ids_digest
    from calibrate import DecisionEngine
    from decode import UnusedNativeField
    require(torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Unexpected runtime')
    argv = list(prov['native_train_argv'])
    argv[argv.index('--output') + 1] = str(out / 'native-output')
    t = build_evaluator({**ready, 'code': str(code), 'nltk_data': str(payload/'resources/nltk')},
                        {**prov, 'native_train_argv': argv}, out)
    meta = t.load_stage(ck)
    require(meta['idx'] == 7 and meta['rank'] == 8 and meta['alpha'] == 16 and t.bank.num_experts == 8 and
            len(t.bank.projections) == 84 and not t.model.training and not t.is_composition, 'Not the final bank')
    gen = t.model.generation_config.to_dict()
    require(gen['num_beams'] == 1 and not gen['do_sample'] and not t.model.config.classifier, 'Not native greedy generation')
    engine = DecisionEngine(gen)
    locked = choice['chosen']
    rule = locked['g'], locked['lam'], locked['tau']
    policies = {}
    with gzip.open(trace, 'rt') as f:
        for line in f:
            task, group, rows = json.loads(line)
            if task not in FOCUS:
                continue
            require(group is None and task not in policies and len(rows) == FOCUS[task], 'Wrong VAL trace coverage')
            policies[task] = {}
            for row in rows:
                q, first, answer = row[:3]
                chosen, cal, called = engine.decide(engine.checked(row), *rule)
                policies[task][q] = dict(top1=first, top1_answer=answer, runner=row[5], runner_answer=row[8],
                                         calibrated=chosen, calibrated_answer=cal, second_called=called)
            require(ids_digest(list(policies[task])) == ready['selection']['val'][task]['all']['ids_sha256'], 'Wrong traced IDs')
    require(set(policies) == set(FOCUS), 'Missing VAL trace')
    from ours_vlt5 import routed_test_step
    predict_path = out / 'blind-predictions.jsonl'
    evaluators = {}
    versions = [p._version for p in t.model.parameters()]
    with predict_path.open('x') as f, torch.no_grad():
        for task, n in FOCUS.items():
            loader = t._loader(task, 'val', grouped=False)
            evaluators[task] = loader.evaluator
            require(len(loader.dataset) == n, 'Incomplete VAL loader')
            ids = []
            for batch in loader:
                # Never provide question IDs, task identities, ranks or reference answers to any generator.
                inputs = {k:batch[k] for k in ('input_ids', 'vis_feats', 'boxes')}
                blind = dict(inputs, cate_labels=UnusedNativeField(), ques_labels=UnusedNativeField())
                actual = routed_test_step(t.model, t.bank, t.router, blind)
                answers = [routed_test_step(t.model, t.bank, t.router, blind, variant='oracle', oracle_task=i)['pred_ans'] for i in range(8)]
                for j,q in enumerate(batch['question_ids']):
                    p = policies[task][q]
                    row = dict(task=task, qid=q, **p, reproduced_top1=int(actual['expert_ids'][j]),
                               reproduced_top1_answer=actual['pred_ans'][j], expert_answers=[a[j] for a in answers])
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    ids.append(q)
                f.flush()
                print('FROZEN_BATCH', task, len(ids), flush=True)
            require(ids == list(policies[task]) and len(set(ids)) == n, 'Native loader vs actual policy IDs')
    require(versions == [p._version for p in t.model.parameters()], 'Generation mutated parameters')
    details = [json.loads(line) for line in predict_path.read_text().splitlines()]
    checks = Counter()
    for r in details:
        a = r['expert_answers']
        for key, result in [('routed-expert',r['reproduced_top1'] == r['top1']), ('routed-answer',r['reproduced_top1_answer'] == r['top1_answer']),
                            ('forced-hard-answer',a[r['top1']] == r['top1_answer']), ('forced-cal-answer',a[r['calibrated']] == r['calibrated_answer'])]:
            checks[key + '-checked'] += 1
            checks[key + '-mismatch'] += not result
        if r['runner_answer'] is not None:
            checks['forced-archived-runner-checked'] += 1
            checks['forced-archived-runner-mismatch'] += a[r['runner']] != r['runner_answer']
    write(out/'parity.json', dict(checks))
    require(all(v == 0 for k,v in checks.items() if k.endswith('-mismatch')), f'Local vs archived VAL parity failure: {checks}')
    normalize = lambda s: ' '.join(s.lower().split())
    scores_path = out / 'questions.jsonl'
    aggregate = {}
    with scores_path.open('x') as f, open(os.devnull,'w') as null, contextlib.redirect_stderr(null):
        for task, ev in evaluators.items():
            items = [r for r in details if r['task'] == task]
            predictions = {k:{} for k in ('top1','calibrated','oracle')}
            for r in items:
                q = r['qid']; d = ev.dataset.id2datum[q]
                require(d['type'] == task and q == f"{d['video']}_{d['qid']}", 'VAL reference identity differs')
                answers = r['expert_answers']
                score = {a: float(ev.evaluate_raw({q:a})['overall']) for a in set(answers)}
                require(all(math.isfinite(v) and 0 <= v <= 100 for v in score.values()), 'Invalid native WUPS')
                refs = [d['answer']]
                if d['video'] in ev.add_ref:  # Match the native evaluator key types, not string coercion.
                    refs.append(ev.add_ref[d['video']][d['qid']])
                exact = [normalize(a) in list(map(normalize, refs)) for a in answers]
                w = [score[a] for a in answers]; best = max(w)
                winners = [i for i,s in enumerate(w) if s == best]
                r.update(question=d['question'], references=refs, expert_wups=w, expert_exact=exact,
                         oracle_wups=best, maximizing_experts=winners, exact_experts=[i for i,b in enumerate(exact) if b])
                for k,idx in [('top1',r['top1']), ('calibrated',r['calibrated']), ('oracle',winners[0])]:
                    predictions[k][q] = answers[idx]
                    r[k + '_wups'] = w[idx]
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
            aggregate[task] = {}
            for k, preds in predictions.items():
                native = float(ev.evaluate_raw(preds)['overall'])
                require(abs(native - sum(r[k+'_wups'] for r in items)/len(items)) < 1e-9, 'Singleton vs task-native mismatch')
                aggregate[task][k] = native
    write(out/'certificate.json', dict(complete=True, split='val', stage=7, tasks=TASKS, focus=FOCUS, files=PINS,
          validated_source_files=len(ready['files_sha256']), model_files=ready['model_files_sha256'], validation_inputs=datafiles,
          selection=locked, parity=checks, scores=aggregate, blind_sha256=sha(predict_path), questions_sha256=sha(scores_path),
          torch=torch.__version__, transformers=transformers.__version__, device=torch.cuda.get_device_name(0),
          driver_sha256=sha(Path(__file__)), generation=gen))
    print('CERTIFIED', aggregate, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True))
