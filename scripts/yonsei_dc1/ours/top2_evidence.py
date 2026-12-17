"""Freeze inputs from the certified D archive, or collect ten parity-gated paired runs."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


RULE = {
    'scope': 'Final-stage A20 and V5, Ours, all native seeds 1993..1997; no training, test fitting or calibration.',
    'ranking': 'Native unnormalized centered ridge scores; argmax first index; mask first, argmax first remaining index.',
    'decision': 'Uncalibrated raw task score + unit-temperature local log_softmax. First head top class uses native global topk tie order; runner-up local class ties prefer first index. Evaluate runner-up only when its raw task score strictly exceeds best first-head joint score; switch only on strictly greater joint score.',
    'primary': 'Exact per-seed final micro percentage point gain paired to the same ordered native predictions; report five-seed mean separately for each setting.',
}
RUN_IDS = [f'D-OURS-{setting}-s{seed}' for setting in ('A20', 'V5') for seed in range(1993, 1998)]
COUNTS = ('n', 'correct_native', 'correct_top2', 'rescued', 'lost', 'task_hits_native', 'task_hits_top2', 'rank2_recovered', 'second_evaluated', 'switched')


def require(ok, text):
    if not ok:
        raise ValueError(text)


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    digest = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(p, data):
    with Path(p).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def freeze(campaign, root):
    inv_path = campaign / 'sema-complete-evidence-inventory.json'
    files = load(inv_path)['files']
    cert_path = campaign / 'sema-full-summary-2788058.json'
    manifest_path = campaign / 'sema-final-config-manifest.json'
    cert, manifest = load(cert_path), load(manifest_path)
    loc = load(campaign / 'sema-full-launch-location.json')
    require(loc['results_complete'] and cert['ok'] and not cert['errors'], 'Campaign not certified')
    require(sha(cert_path) == files['full-summary.json']['sha256'], 'Summary mismatch')
    manifest_hash = sha(manifest_path)
    require(manifest_hash == cert['manifest_sha256'] == files['configs/manifest.json']['sha256'] and loc['manifest'] == files['configs/manifest.json']['path'], 'Manifest mismatch')
    rows = []
    for run_id in RUN_IDS:
        spec, = [r for r in manifest['runs'] if r['run_id'] == run_id]
        row, = [r for r in cert['runs'] if r['run_id'] == run_id]
        reload = row['reload']
        stage = spec['tasks'] - 1
        cp = row['checkpoint_evidence']['checkpoints'][stage]
        require(reload['reload_exact'] is True and reload['variant'] == 'native' and cp['task'] == stage == reload['task'] and reload['checkpoint'] == str(Path(spec['run_dir']) / cp['file']), 'Uncertified checkpoint')
        pinned = {name: files[f'runs/{run_id}/{name}']['sha256'] for name in ('config.json', 'provenance.json', 'reload.json', 'reload_predictions.npz', 'stage_metrics.jsonl')}
        require(pinned['provenance.json'] == row['provenance_sha256'] and pinned['config.json'] == spec['config_sha256'] and pinned['stage_metrics.jsonl'] == row['stage_metrics_sha256'], 'Inconsistent source evidence')
        rows.append(dict(spec, files=pinned, checkpoint=reload['checkpoint'], checkpoint_sha256=cp['sha256'], n=reload['evaluation_count'], native_prediction_sha256=reload['prediction_sha256'], native_reported_micro=row['metrics']['micro_final']))
    root.mkdir(parents=True, exist_ok=True)
    save(root / 'preregistration.json', dict(rule=RULE, manifest=loc['manifest'], manifest_sha256=manifest_hash, certified_summary_sha256=sha(cert_path), inventory_sha256=sha(inv_path), rows=rows))


def paired_counts(a, boundaries):
    import numpy as np
    true = a['targets']
    task = np.searchsorted(boundaries[1:], true, side='right')
    native, adaptive = a['predictions'][:, 0] == true, a['top2_class'] == true
    first, second = a['experts'] == task, a['runner_up'] == task
    count = np.count_nonzero
    return {k: int(v) for k, v in zip(COUNTS, (len(true), count(native), count(adaptive), count(adaptive & ~native), count(native & ~adaptive), count(first), count(first | second), count(~first & second), count(a['second_evaluated']), count(a['switched'])))}


def canonical_native(a):
    import numpy as np
    h = hashlib.sha256()
    for key in ('experts', 'indices', 'predictions', 'targets'):
        h.update(key.encode() + b'\0')
        h.update(np.asarray(a[key], dtype='<i8').tobytes())
    return h.hexdigest()


def rates(c):
    return dict(native_micro_pct=100*c['correct_native']/c['n'], top2_micro_pct=100*c['correct_top2']/c['n'], gain_pp=100*(c['correct_top2']-c['correct_native'])/c['n'], native_task_recall=c['task_hits_native']/c['n'], top2_task_recall=c['task_hits_top2']/c['n'], missed_task_rank2_fraction=c['rank2_recovered']/(c['n']-c['task_hits_native']) if c['n']>c['task_hits_native'] else None, second_fraction=c['second_evaluated']/c['n'])


def collect(root, output):
    import numpy as np
    prereg = root / 'preregistration.json'
    pins = load(prereg)
    require(pins['rule'] == RULE and [p['run_id'] for p in pins['rows']] == RUN_IDS, 'Unregistered comparison')
    rows, errors = [], {}
    for p in pins['rows']:
        run_id = p['run_id']
        try:
            dest = root / 'results' / run_id
            row = load(dest / 'result.json')
            arrays = dest / 'predictions.npz'
            require(row['parity_exact'] is True and row['run_id'] == run_id and row['setting'] == p['setting'] and row['seed'] == p['seed'] and row['preregistration_sha256'] == sha(prereg), 'Wrong identity or parity')
            require(row['checkpoint_sha256'] == p['checkpoint_sha256'] and sha(arrays) == row['arrays_sha256'], 'Checkpoint/array mismatch')
            with np.load(arrays, allow_pickle=False) as a:
                require(canonical_native(a) == p['native_prediction_sha256'] == row['native_prediction_sha256'], 'Native ordered hash mismatch')
                c = paired_counts(a, row['boundaries'])
                require(all(c[k] == row[k] for k in COUNTS) and c['n'] == p['n'] and np.array_equal(a['indices'], np.arange(c['n'])), 'Coverage/count mismatch')
            require(round(rates(c)['native_micro_pct'], 2) == p['native_reported_micro'], 'Historical accuracy mismatch')
            rows.append(dict(row, **rates(c)))
        except Exception as exc:
            errors[run_id] = f'{type(exc).__name__}: {exc}'
    report = dict(complete=not errors, rule=RULE, preregistration_sha256=sha(prereg), errors=errors, rows=rows)
    if not errors:
        groups = {}
        for setting in ('A20', 'V5'):
            five = [r for r in rows if r['setting'] == setting]
            require([r['seed'] for r in five] == list(range(1993, 1998)), 'Missing seeds')
            pooled = {k:sum(r[k] for r in five) for k in COUNTS}
            groups[setting] = dict(seeds=[r['seed'] for r in five], pooled=pooled, pooled_rates=rates(pooled), mean_across_seeds={k:statistics.mean(r[k] for r in five) for k in rates(pooled)}, paired_gain_sd_ddof1_pp=statistics.stdev(r['gain_pp'] for r in five))
        report['groups'] = groups
    save(output, report)
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest='action', required=True)
    for action in ('freeze', 'collect'):
        pp = cmd.add_parser(action)
        pp.add_argument('--root', required=True, type=Path)
        pp.add_argument('--campaign' if action == 'freeze' else '--output', required=True, type=Path)
    args = cli.parse_args()
    if args.action == 'freeze':
        freeze(args.campaign, args.root)
    else:
        collect(args.root, args.output)
