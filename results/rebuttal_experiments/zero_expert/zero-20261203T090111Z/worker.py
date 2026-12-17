"""One final-CH inference worker. Validation lock is published before opening test traces/loaders."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ASSETS = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
MANIFEST = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
# task1a_warm_comp/warm6666-20261202T111617Z/summary.json and xattn-o-comp/results-report.json.
FOLD_CERTS = {
    'qv': {
        'G0': 'b41cb54772ffb6ecad2db8dd3e1a4997108df63fa23fd13224b5496510b4a2ec',
        'G1': '3ad0b7bfe85db4fb8fe16c5fe1be960d99114e18e08becf342a79081805e2503',
        'G2': '209d767e54d772504abddf7275b9ed1930541bd50d5ecd557f1eea9427299ea7',
        'G3': '2533845038069365e41b59f84a77230252b0f8c4f7b28f1a736f836f0a851114',
        'G4': '81a0a77224759ead1866912d3dc3824e93ee36019b0543e42018e33eaaffaf60',
    },
    'qvo': {
        'G0': 'e9e08673f78cd5de375bb2672a44ed512109db5f1fedf9715f689fca83f180bb',
        'G1': '421dcb0aed7b0a5796e5927970c3e8e80666e5b569a873b587b2841b882a5151',
        'G2': 'cad9b80cc7ff7fe27a2b86bf6aadab8bd2662b3511e4499e7cd75f7483c1a009',
        'G3': '344d0f065cd9973a927b223847ba55104da372739bbd129cfd6d494733996c6b',
        'G4': '3a862335e2fd75543e7f2ad41fde2cfde927a054509a9dc34a5069cbc445b42b',
    },
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked(path, digest):
    require(sha(path) == digest, f'Historical/input SHA mismatch: {path}')
    return path


def file_module(name, path):
    # Staging directories are named after attempts, not importable Python packages.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sealed(assets):
    # Verify executable dependencies before importing them, just as the warm-Q/V worker does.
    manifest = assets.parent / ('control/manifest.json' if assets == ASSETS else 'manifest.json')
    entries = json.loads(checked(manifest, MANIFEST).read_text())['entries']
    for name, entry in entries.items():
        if name.startswith(('scripts/', 'ours_core/', 'artifacts/')) and name.endswith(('.py', '.json')):
            checked(assets / name, entry['sha256'])
    native = assets / 'scripts/sclab3/xattn_o_comp'
    sys.path.insert(0, str(native))
    import protocol
    return protocol, file_module('sealed_composition_worker', native / 'worker.py')


def historical(p, args):
    ref, bank, fold = args.reference, args.bank, args.fold
    cert_name, evidence_key = ('fold.json', 'sha256') if bank == 'qv' else ('summary.json', 'evidence_sha256')
    cert = p.read(checked(ref / cert_name, FOLD_CERTS[bank][fold]))
    evidence = cert[evidence_key]
    training = p.read(checked(ref / 'training.json', evidence['training.json']))
    sel_name = 'validation-selection.json'
    sel = p.read(checked(ref / sel_name, evidence[sel_name]))
    ck = training['checkpoints']['ours_stage_07_CH.pth']
    checked(args.checkpoint, ck)
    ready = p.reference()
    counts = {f'{t}:{g}': p.population(ready, 'val', t, g)['count'] for t, g in p.parts(fold, 'val')}
    require(sel['split'] == 'val' and sel['fold'] == cert['fold'] == fold and
            sel['checkpoint_sha256'] == ck and sel['training_sha256'] == evidence['training.json'] and
            sel['decisions_sha256'] == evidence['val-decisions.jsonl.gz'] and
            sel['counts'] == counts and sel['n'] == sum(counts.values()) and
            training['profile'] == cert['profile'], 'Wrong final CH validation selection or population')
    p.verify_selection(sel)
    return training, sel, evidence


def panel_parts(p, ready, fold, split, path):
    """Consume the ordered archive, including off-panel anchors/all rows without double scoring them."""
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for task, group in p.parts(fold, split):
            line = stream.readline()
            require(bool(line), f'Missing {split} trace part: {task}/{group}')
            t, g, records = json.loads(line)
            ids = [r[0] for r in records]
            expected = p.population(ready, split, task, group)
            require((t, g) == (task, group) and len(set(ids)) == len(ids) == expected['count'] and
                    p.digest(ids) == expected['ids_sha256'], f'Wrong historical {split} population: {task}/{group}')
            if task != 'CW' and group is not None:
                require(split == 'test' or group != fold, 'Held-out group in validation')
                yield task, group, records
        require(not stream.read(1), f'Extra historical {split} trace parts')


def native_parity(row, rec, engine, rule):
    expert, answer, _ = engine.decide(engine.checked(rec), *rule)
    actual = (row['question_id'], row['top1_expert'], row['top1'], row['calibrated_expert'], row['calibrated'])
    require(actual == (rec[0], rec[1], rec[2], expert, answer), f'Native route/answer parity failed: {rec[0]}')


def run_panel(p, score, model, ready, args, sel, trace, split, lock=None):
    from calibrate import DecisionEngine
    is_val = split == 'val'
    require(is_val == (lock is None), 'Test requires locked settings')
    gammas = score.GAMMAS if is_val else (lock['gamma'],)
    chosen = sel['chosen']
    rule = (chosen['g'], chosen['lam'], chosen['tau'])
    engine = DecisionEngine(sel['generation'])
    rows = []
    current_task = None
    groups = None
    started = time.monotonic()
    dest = args.out / f'{split}-samples.jsonl.gz'
    with gzip.open(dest, 'xt', encoding='utf-8', compresslevel=1) as out:
        for task, group, records in panel_parts(p, ready, args.fold, split, trace):
            if task != current_task:
                groups = None  # native loaders may retain substantial feature arrays
                groups = model.trainer._loader(task, split, grouped=True)
                current_task = task
            loader = groups[group]
            require(len(loader.dataset) == len(records), f'Wrong native dataset size: {split}/{task}/{group}')
            position = 0
            for batch in loader:
                outputs = model.batch(batch, task, gammas=gammas, check_endpoints=is_val and not rows,
                                      include_oracle=not is_val)
                ids = batch['question_ids']
                require(len(outputs) == len(ids) and position + len(ids) <= len(records), 'Wrong decoded batch size')
                for qid, value in zip(ids, outputs):
                    rec = records[position]
                    require(qid == rec[0], f'Wrong native loader ID/order: {qid} != {rec[0]}')
                    native_parity(value, rec, engine, rule)
                    position += 1
                    answers = dict(base=value['base'], mix=value['prob_mix'], top1=value['top1'], cal=value['calibrated'])
                    if is_val:
                        answers.update({score.soft_key(g): value['soft'][str(float(g))] for g in gammas})
                    else:
                        answers.update(oracle=value['oracle'], soft=value['soft'][str(float(lock['gamma']))])
                    row = score.sample(loader.evaluator, bank=args.bank, fold=args.fold, split=split, task=task,
                                       group=group, question_id=qid, probabilities=value['p'], entropy=value['entropy'],
                                       answers=answers)
                    row.update(router_scores=value['router_scores'], top1_expert=value['top1_expert'],
                               calibrated_expert=value['calibrated_expert'])
                    if not is_val:
                        score.apply_hard(row, lock['tau'])
                        row['soft_base_weight'] = value['entropy'] ** lock['gamma']
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
                    rows.append(row)
            require(position == len(records), f'Native loader truncated: {split}/{task}/{group}')
            print(f'{split} {task}/{group} verified={position} cumulative_qps={len(rows)/(time.monotonic()-started):.2f}', flush=True)
    return rows


def run(args):
    score = file_module('zero_expert_scoring', HERE / 'scoring.py')
    p, native = sealed(args.assets)
    training, selection, evidence = historical(p, args)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = args.out / 'inputs'
    inputs.mkdir()
    p.materialize(args.assets, inputs, args.fold)
    ready, _ = native.native_setup(args.assets, inputs, args.fold)
    Model = file_module('zero_expert_model', HERE / 'model.py').Model
    model = Model(ready, training, args.checkpoint, args.bank, args.fold, args.out, selection)
    history = dict(bank=args.bank, fold=args.fold, checkpoint_sha256=selection['checkpoint_sha256'],
                   certificate_sha256=FOLD_CERTS[args.bank][args.fold], selection_sha256=evidence['validation-selection.json'],
                   historical_rule=selection['chosen'], manifest_sha256=MANIFEST,
                   source_sha256={n: sha(HERE / n) for n in ('worker.py', 'model.py', 'scoring.py')})
    trace = checked(args.reference / 'val-decisions.jsonl.gz', evidence['val-decisions.jsonl.gz'])
    val = run_panel(p, score, model, ready, args, selection, trace, 'val')
    lock = score.select(val)
    lock.update(history=history, val_samples_sha256=sha(args.out / 'val-samples.jsonl.gz'), validation_parity_n=len(val))
    p.publish(args.out / 'lock.json', lock)
    del val

    # No test loader, answer trace, or score matrix is opened until selection has been serialized.
    lock = p.read(args.out / 'lock.json')
    ev = p.read(checked(args.reference / 'evaluation.json', evidence['evaluation.json']))
    stage = ev['stages'][7]
    require(ev['fold'] == args.fold and ev['selection_sha256'] == history['selection_sha256'] and
            (stage['stage'], stage['task'], stage['checkpoint_sha256']) == (7, 'CH', history['checkpoint_sha256']) and
            stage['trace_sha256'] == evidence['decisions-07.jsonl.gz'], 'Mismatched archived final test evidence')
    trace = checked(args.reference / 'decisions-07.jsonl.gz', stage['trace_sha256'])
    rows = run_panel(p, score, model, ready, args, selection, trace, 'test', lock)
    report = score.summarize(rows, lock)
    for panel in ('novel', 'seen'):
        for mode, old in [('top1', 'hard'), ('cal', 'cal')]:
            for task in p.TASKS[1:]:
                value = report['scores'][panel][mode][task]
                expected = ev['matrices'][old][panel]['CH'][task]
                require(math.isclose(value, expected, rel_tol=0, abs_tol=1e-8),
                        f'Native WUPS parity failed: {panel}/{mode}/{task}: {value} != {expected}')
    report.update(history=history, validation_lock_sha256=sha(args.out / 'lock.json'),
                  test_samples_sha256=sha(args.out / 'test-samples.jsonl.gz'),
                  test_parity_n=len(rows), historical_trace_sha256=stage['trace_sha256'])
    p.publish(args.out / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, choices=FOLD_CERTS)
    parser.add_argument('--fold', required=True, choices=FOLD_CERTS['qv'])
    parser.add_argument('--assets', type=Path, default=ASSETS)
    for name in ('checkpoint', 'reference', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    for name in ('checkpoint', 'reference', 'assets', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)


if __name__ == '__main__':
    main()
