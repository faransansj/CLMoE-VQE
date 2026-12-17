"""Task 1A only: operator-run, fresh Warm Q/V composition on the sealed input payload."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SEALED = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
PIN = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
METHOD = 'warm_qv'
SCOPE = 'task1a_warm_comp'
FOLDS = ('G0', 'G1', 'G2', 'G3', 'G4')
PHASES = ('train', 'validate', 'test')


def need(ok, why):
    if not ok:
        raise ValueError(why)


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dependencies(assets):
    manifest = assets.parent / ('control/manifest.json' if assets == SEALED else 'manifest.json')
    need(checksum(manifest) == PIN, 'Not the sealed composition input manifest')
    entries = json.loads(manifest.read_text())['entries']
    shared = assets / 'scripts/sclab3/xattn_o_comp'
    paths = [k for k in entries if k.startswith(('scripts/', 'ours_core/', 'artifacts/')) and k.endswith(('.py', '.json'))]
    for name in paths:
        need(checksum(assets / name) == entries[name]['sha256'], 'Changed sealed dependency: ' + name)
    sys.path.insert(0, str(shared))
    import protocol as p
    return p


def profile(p, fold):
    # The source payload, not the checkout trainer, actually calls previous_qv on this branch.
    cfg = p.ours_config(p.reference(), 'nextqa-composition', fold, 'full', mode='expand', eval_split='test')
    cfg.update(lr=0.001, target_profile='qv', initialization='previous_qv')
    need(cfg['tasks'] == p.TASKS and cfg['seed'] == 6666 and cfg['router_memory'] == 62 and
         not cfg['memory'] and cfg['expected_group_segments'] == 33, 'Wrong Warm Q/V profile')
    return cfg


def program_id():
    return {name: checksum(HERE / name) for name in ('run.py', 'science.py')}


def identity(attempt):
    return dict(scope=SCOPE, method=METHOD, attempt=attempt, input_manifest=PIN, program_sha256=program_id())


def metrics(p, matrices):
    cells = p.cells_from(matrices)  # checks both complete triangles in chronological order
    tasks6 = [t for t in p.TASKS[1:] if t != 'DB']
    return {policy: {panel: dict(AP7=cell['metrics'][panel]['AP'],
                                 AP6=sum(cell['matrices'][panel]['CH'][t] for t in tasks6) / 6,
                                 BWT=cell['metrics'][panel]['BWT'])
                     for panel in ('novel', 'seen')} for policy, cell in cells.items()}


def evidence_names(tasks):
    names = ['admission.json', 'launch-admission.json', 'population.json', 'training.json', 'strict-reload.json',
             'validation-selection.json', 'val-decisions.jsonl.gz', 'evaluation.json', 'matrix.csv',
             'snap/ours_final.pth', *(phase+'.log' for phase in PHASES)]
    for i, t in enumerate(tasks):
        names.extend([f'decisions-{i:02}.jsonl.gz', f'predictions-{i:02}.jsonl.gz',
                      f'snap/warm_init_{i:02}.json', f'snap/ours_stage_{i:02}_{t}.pth'])
    return names


def certify(p, out, fold, marker, cfg):
    ready = p.reference()
    pop = p.read(out/'population.json'); admission = p.read(out/'launch-admission.json')
    tr = p.read(out/'training.json'); val = p.read(out/'validation-selection.json')
    ev = p.read(out/'evaluation.json'); strict = p.read(out/'strict-reload.json')
    hashes = {n: checksum(out/n) for n in evidence_names(p.TASKS)}
    need(pop['identity'] == marker and pop['profile'] == tr['profile'] == cfg and pop['fold'] == fold and
         pop['readiness_sha256'] == p.READINESS_SHA and pop['dimensions'] == p.dimensions(ready, fold) and
         tr['gpu'] == 'NVIDIA L40S' and tr['uuid'] == admission['device']['uuid'], 'Mismatched training identity')
    p.verify_selection(val)
    need(val['split'] == 'val' and val['fold'] == fold and val['n'] == pop['dimensions']['val']['eligible'] and
         val['training_sha256'] == hashes['training.json'] and val['decisions_sha256'] == hashes['val-decisions.jsonl.gz'] and
         val['checkpoint_sha256'] == hashes['snap/ours_stage_07_CH.pth'] and
         ev['selection_sha256'] == hashes['validation-selection.json'], 'Mismatched fold-specific validation lock')
    need(strict == dict(exact=True, checkpoint_sha256=hashes['snap/ours_final.pth']) and
         ev['fold'] == fold and ev['hard_stage_parity'] is True and len(ev['stages']) == len(p.TASKS), 'Incomplete strict replay')
    for i, task in enumerate(p.TASKS):
        stage = ev['stages'][i]
        need((stage['stage'], stage['task']) == (i,task) and
             stage['checkpoint_sha256'] == hashes[f'snap/ours_stage_{i:02}_{task}.pth'] and
             tr['receipts'][str(i)] == hashes[f'snap/warm_init_{i:02}.json'] and
             stage['trace_sha256'] == hashes[f'decisions-{i:02}.jsonl.gz'] and
             stage['predictions_sha256'] == hashes[f'predictions-{i:02}.jsonl.gz'] and
             [(r['task'],r['group'],r['n'],r['ids_sha256']) for r in stage['parts']] ==
             [(t,g,p.population(ready,'test',t,g)['count'],p.population(ready,'test',t,g)['ids_sha256'])
              for t,g in p.parts(fold,'test',i)], 'Incomplete native stage coverage: ' + task)
    return dict(identity=marker, status='verified', fold=fold, profile=cfg, device=admission['device'],
                sha256=hashes, metrics=metrics(p, ev['matrices']))


def aggregate(p, root, marker, *, verify):
    folds = {}
    for fold in FOLDS:
        out = root / fold
        cert = p.read(out / 'fold.json')
        expected = certify(p, out, fold, marker, profile(p, fold))
        need(cert == expected, 'Unmatched fold certificate: ' + fold)
        folds[fold] = dict(metrics=cert['metrics'], certificate_sha256=checksum(out / 'fold.json'))
    mean = {policy: {panel: {k: sum(folds[f]['metrics'][policy][panel][k] for f in FOLDS) / 5
                             for k in ('AP7', 'AP6', 'BWT')} for panel in ('novel', 'seen')}
            for policy in ('hard', 'cal')}
    rows = [('fold', 'policy', 'panel', 'AP7', 'AP6', 'BWT')]
    for fold, values in [*((f, folds[f]['metrics']) for f in FOLDS), ('macro_mean', mean)]:
        for pol, panels in values.items():
            for panel, v in panels.items():
                rows.append((fold, pol, panel, v['AP7'], v['AP6'], v['BWT']))
    report = dict(**marker, status='verified', folds=folds, macro_mean=mean, training_tasks=p.TASKS,
                  ap7_tasks=p.TASKS[1:], ap6_tasks=[t for t in p.TASKS[1:] if t != 'DB'], bwt_tasks=p.TASKS[1:-1])
    if verify:
        need(p.read(root/'summary.json') == report, 'Aggregate summary does not match the five folds')
        with (root/'metrics.csv').open(newline='') as stream:
            need(list(csv.reader(stream)) == [[str(x) for x in r] for r in rows], 'Metric CSV does not match')
        print('VERIFIED', root/'summary.json')
    else:
        with (root/'metrics.csv').open('x', newline='') as stream:
            csv.writer(stream).writerows(rows)
        p.publish(root/'summary.json', report)


def admission(assets, uuid, attempt):
    from campaign import assigned_host
    assigned_host()
    sys.path.insert(0, str(assets / 'scripts/sclab3/xattn_o_v1'))
    from preflight import check
    # Reuse only the reviewed receipt verifier, never its previous campaign's receipt.
    import allocation
    allocation.CAMPAIGN = SCOPE + '-' + attempt
    allocation.RECEIPT = Path('/run') / (allocation.CAMPAIGN + '-allocation.json')
    report = check(receipt=allocation.accepted)
    eligible = [g for g in report.get('idle_l40s', []) if g['uuid'] == uuid]
    need(len(eligible) == 1, 'Assigned L40S not admitted: ' + json.dumps(report))
    ram = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    need(ram >= 56*(1<<30), 'Need 48 GiB RAM plus 8 GiB host headroom')
    return dict(report=report, device=eligible[0], accepted_receipt_scope=allocation.CAMPAIGN, available_ram_bytes=ram)


def run_fold(p, assets, root, fold, marker):
    # Linux AF_UNIX listener addresses must fit even after multiprocessing adds its own suffix.
    with tempfile.TemporaryDirectory(prefix='mp-', dir=assets.parents[1]) as tmp:
        _run_fold(p, assets, root, fold, marker, tmp)


def _run_fold(p, assets, root, fold, marker, tmp):
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    out = root / fold
    need(not out.exists(), 'Existing fold: preserve the attempt, do not overwrite')
    need(shutil.disk_usage(root).free >= 20*(1<<30), 'Need measured 3 GiB fold budget plus 17 GiB headroom')
    admitted = admission(assets, uuid, marker['attempt'])
    out.mkdir()
    cache = out / 'cache'; cache.mkdir()
    p.publish(out / 'admission.json', admitted)
    # Keep the original materializer receipt separate: it describes the asset donor (+O), not this treatment.
    inputs = out / 'inputs'; inputs.mkdir()
    donor = p.materialize(assets, inputs, fold)
    cfg = profile(p, fold)
    p.publish(out / 'population.json', dict(identity=marker, profile=cfg, fold=fold, dimensions=donor['dimensions'],
                                           input_sha256=donor['input_sha256'], readiness_sha256=p.READINESS_SHA))
    env = dict(PATH=str(assets / 'python/bin') + ':/usr/bin:/bin', HOME=str(cache), TMPDIR=str(tmp),
               TORCH_HOME=str(cache / 'torch'), TRITON_CACHE_DIR=str(cache / 'triton'), CUDA_CACHE_PATH=str(cache / 'cuda'),
               XDG_CACHE_HOME=str(cache), HF_HOME=str(cache/'hf'), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=uuid, LC_ALL='C.UTF-8', NLTK_DATA=str(assets / 'resources/nltk'))
    # Admission again after hashing/materialization, immediately before the first trainer is spawned.
    p.publish(out / 'launch-admission.json', admission(assets, uuid, marker['attempt']))
    for phase in PHASES:
        argv = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=1', '--',
                str(HERE/'science.py'), phase, str(assets), str(out), fold]
        print(f'{fold}: {phase} -> {out}/{phase}.log', flush=True)
        with (out / (phase + '.log')).open('x') as log:
            subprocess.run(argv, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    p.publish(out / 'fold.json', certify(p, out, fold, marker, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan','check-inputs','init','fold','aggregate','verify'))
    parser.add_argument('--attempt'); parser.add_argument('--fold', choices=FOLDS)
    parser.add_argument('--assets', type=Path, default=SEALED)
    args = parser.parse_args(); assets = args.assets.resolve(strict=True)
    p = dependencies(assets)
    if args.command == 'plan':
        print(json.dumps({f: dict(profile=profile(p, f), dimensions=p.dimensions(p.reference(), f),
                                  flags=p.ours_flags(profile(p, f), Path('snap'))) for f in FOLDS}, indent=2)); return
    need(args.attempt and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.attempt), 'Supply a fresh --attempt ID')
    os.umask(0o077)
    root = Path.cwd() / 'results/rebuttal_experiments' / SCOPE / args.attempt
    need(root == root.resolve() and not root.is_relative_to(assets.parent), 'Refusing symlinks or a sealed campaign output')
    marker = identity(args.attempt)
    if args.command == 'check-inputs':
        # Prove input/model/source bytes and native CSV populations without training, importing torch or using a GPU.
        dest = root.parent / 'input-checks' / args.attempt
        dest.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            verified = p.materialize(assets, Path(temp), FOLDS[0])
        p.publish(dest/'cpu-asset-check.json', dict(**marker, kind='input_check_only', training_started=False,
                  readiness_sha256=p.READINESS_SHA, input_sha256=verified['input_sha256'],
                  dimensions={f:p.dimensions(p.reference(),f) for f in FOLDS}))
        print('INPUT_CHECK_ONLY', dest/'cpu-asset-check.json'); return
    if args.command == 'init':
        root.mkdir(parents=True, exist_ok=False); p.publish(root / 'attempt.json', marker); print(root); return
    need(p.read(root / 'attempt.json') == marker, 'Wrong attempt identity or changed worker sources')
    if args.command in ('aggregate', 'verify'):
        aggregate(p, root, marker, verify=args.command == 'verify'); return
    need(assets == SEALED and Path(sys.executable).resolve() == (assets/'python/bin/python3.10').resolve() and
         root.stat().st_dev == assets.stat().st_dev and args.fold, 'Require SCLAB3 staged interpreter, fold and /data output')
    lockfile = root.parent / ('device-' + os.environ.get('CUDA_VISIBLE_DEVICES','').replace('/','_') + '.lock')
    with lockfile.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_fold(p, assets, root, args.fold, marker)


if __name__ == '__main__':
    main()
