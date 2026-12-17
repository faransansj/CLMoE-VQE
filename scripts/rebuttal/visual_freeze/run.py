"""C1 only: offline planning/recovery and an explicitly authorized five-L40S batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SEALED = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
LOCAL = Path('artifacts/sclab3/xattn-o-comp/payload')
PIN = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
CONTROL_REPORT = '0e0dda3f421b870974e75476eda19e03e5a0001ef6ced206a95a94a0f8f31b23'
WARM_CODE = {'run.py': 'b98ab05f873a4cd875f0dbb2a7ba8b978c8f52ad599d1ff7cab7472a5faab6d0',
             'science.py': 'd8d9cf70e04c37d1f5bc80fffd06fd36c0f169801b7d2da0e3267b7dab2a25ab'}
FOLDS = ('G0', 'G1', 'G2', 'G3', 'G4')
PHASES = ('train', 'validate', 'test')
GIB = 1 << 30
UUID = r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}'
SCOPE = 'visual_freeze'
METHOD = 'cw_shared_frozen_visual_qv_o'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def attempt_id(value):
    need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value), 'Invalid attempt ID')
    return value


def program_id():
    return {f.name: checksum(f) for f in sorted(HERE.glob('*.py'))}


def dependencies(assets):
    assets = assets.resolve(strict=True)
    manifest = assets.parent / ('control/manifest.json' if assets == SEALED else 'manifest.json')
    need(checksum(manifest) == PIN, 'Wrong sealed composition manifest')
    for name, meta in read(manifest)['entries'].items():
        if name.startswith(('scripts/', 'ours_core/', 'artifacts/')) and name.endswith(('.py', '.json')):
            need(checksum(assets / name) == meta['sha256'], 'Changed sealed dependency: ' + name)
    sys.path.insert(0, str(assets / 'scripts/sclab3/xattn_o_comp'))
    import protocol
    return protocol


def profile(p, fold):
    return dict(p.profile(p.reference(), fold), visual_treatment='cw_shared_frozen')


def parent_1a(warm_id):
    root = Path.cwd() / 'results/rebuttal_experiments/task1a_warm_comp' / attempt_id(warm_id)
    need(root.resolve(strict=True) == root, 'Require original, non-symlinked 1A result path')
    summary = read(root / 'summary.json')
    need(summary['scope'] == 'task1a_warm_comp' and summary['method'] == 'warm_qv' and
         summary['attempt'] == warm_id and summary['status'] == 'verified' and summary['input_manifest'] == PIN and
         summary['program_sha256'] == WARM_CODE and set(summary['folds']) == set(FOLDS), 'Incomplete/incompatible 1A')
    certs = {fold: checksum(root / fold / 'fold.json') for fold in FOLDS}
    need(all(summary['folds'][fold]['certificate_sha256'] == sha for fold, sha in certs.items()), 'Changed 1A fold receipt')
    return dict(attempt=warm_id, summary_sha256=checksum(root / 'summary.json'),
                metrics_sha256=checksum(root / 'metrics.csv'), fold_sha256=certs)


def recover(args):
    # The original verifier rehashes every bank, prediction, log, etc.; copying summaries alone cannot pass.
    need(socket.gethostname().split('.')[0] != 'user-G5500-V7', 'Run recovery on the receiving workstation, not SCLAB3')
    verifier = HERE.parent / 'warm_comp/run.py'
    need(all(checksum(verifier.parent / f) == sha for f, sha in WARM_CODE.items()), 'Unknown 1A verifier')
    assets = LOCAL.resolve(strict=True)
    need(checksum(assets.parent / 'manifest.json') == PIN, 'Wrong local payload')
    subprocess.run([str(assets / 'python/bin/python3.10'), '-B', str(verifier), 'verify', '--assets', str(assets),
                    '--attempt', attempt_id(args.after_1a)], check=True)
    receipt = dict(kind='full_local_1a_recovery', receiving_host=socket.gethostname(),
                   c1_attempt=args.attempt, program_sha256=program_id(), parent_1a=parent_1a(args.after_1a))
    root = Path('results/visual_freeze-preparation') / args.attempt
    root.mkdir(parents=True, exist_ok=False)
    dest = root / 'recovery.json'
    publish(dest, receipt)
    print(checksum(dest), dest)


def budget(path):
    b = read(path)
    # Floors are conservative operator allowances, not observed C1 peaks. Never silently accept a smaller bound.
    for key, floor in [('er_transient_gib', 8), ('c1_retained_gib_per_fold', 3), ('c1_transient_gib_per_fold', 3)]:
        need(type(b.get(key)) is int and b[key] >= floor, f'{key} must be a whole GiB >= {floor}')
    need(isinstance(b.get('basis'), str) and b['basis'].strip(), 'Document evidence for the upper bounds, otherwise do 1B first')
    er = 40 + b['er_transient_gib']  # Five 8 GiB ER fold allowances, above the ~36 GB of model weights alone.
    c1 = len(FOLDS) * (b['c1_retained_gib_per_fold'] + b['c1_transient_gib_per_fold'])
    return dict(**{k: b[k] for k in ('er_transient_gib', 'c1_retained_gib_per_fold', 'c1_transient_gib_per_fold', 'basis')},
                er_retained_gib=40, er_reserve_bytes=er*GIB, c1_peak_bytes=c1*GIB, disk_headroom_bytes=17*GIB,
                required_free_bytes=(er+c1+17)*GIB, required_available_ram_bytes=(48*len(FOLDS)+8)*GIB)


def resources(base, b, *, reserved):
    available = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    free = shutil.disk_usage(base).free
    required = b['required_free_bytes'] - reserved
    need(free >= required, f'1B-first: /data free {free} < {required} bytes after {reserved} bytes reserved')
    need(available >= b['required_available_ram_bytes'], f'Insufficient aggregate MemAvailable: {available} bytes')
    return dict(free_bytes=free, required_free_bytes=required, er_physically_reserved_bytes=reserved,
                available_ram_bytes=available, required_available_ram_bytes=b['required_available_ram_bytes'])


def assignments(values):
    need(len(values) == len(FOLDS) and all(re.fullmatch(UUID, u) for u in values) and
         len(set(u.lower() for u in values)) == len(FOLDS), 'Supply five distinct, currently assigned full GPU UUIDs in G0..G4 order')
    return dict(zip(FOLDS, values))


def admissions(assigned, attempt, resources_now):
    from preflight import check
    import allocation
    # The trusted, root-owned receipt names explicit UUIDs. Verify the UUID+PID separately on each use.
    allocation.CAMPAIGN = 'c1-visual-freeze-' + attempt
    allocation.RECEIPT = Path('/run') / (allocation.CAMPAIGN + '-allocation.json')
    report = check(receipt=allocation.accepted)
    by_uuid = {row['uuid']: row for row in report.get('idle_l40s', [])}
    need(all(u in by_uuid for u in assigned.values()) and len({by_uuid[u]['minor'] for u in assigned.values()}) == len(FOLDS),
         'Not all assigned L40S passed current preflight: ' + json.dumps(report))
    return {f: dict(device=by_uuid[u], report=report, accepted_receipt_scope=allocation.CAMPAIGN, resources=resources_now)
            for f, u in assigned.items()}


def run_fold(root, fold, uuid, inherited):
    with tempfile.TemporaryDirectory(prefix='mp-', dir=SEALED.parents[1]) as tmp:
        return _run_fold(root, fold, uuid, inherited, tmp)


def _run_fold(root, fold, uuid, inherited, tmp):
    out = root / fold
    cache = out / 'cache'
    env = dict(PATH=str(SEALED / 'python/bin') + ':/usr/bin:/bin', HOME=str(cache), TMPDIR=tmp,
               XDG_CACHE_HOME=str(cache), HF_HOME=str(cache/'hf'), TORCH_HOME=str(cache/'torch'),
               CUDA_CACHE_PATH=str(cache/'cuda'), TRITON_CACHE_DIR=str(cache/'triton'), HF_HUB_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONHASHSEED='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=uuid, C1_CONTROL=str(SEALED.parent/'runs'/fold), LC_ALL='C.UTF-8',
               NLTK_DATA=str(SEALED/'resources/nltk'), WANDB_MODE='disabled')
    codes = {}
    for phase in PHASES:
        cmd = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=1',
               '--', str(HERE/'worker.py'), phase, str(SEALED), str(out), fold]
        with (out / (phase + '.log')).open('x') as log:
            codes[phase] = subprocess.run(cmd, env=env, cwd=out, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, pass_fds=inherited).returncode
        if codes[phase]:
            break
    publish(out/'exit.json', dict(fold=fold, returncodes=codes, uuid=uuid))
    return codes == dict.fromkeys(PHASES, 0)


def launch(args):
    need(Path.cwd() == SEALED.parents[1] and SEALED.resolve(strict=True) == SEALED and
         Path(sys.executable).resolve() == (SEALED/'python/bin/python3.10').resolve(strict=True),
         'Launch only from /data/midori with the sealed interpreter')
    p = dependencies(SEALED)
    sys.path.append(str(SEALED / 'scripts/sclab3/xattn_o_v1'))
    from dispatch import owner_host
    owner_host()
    assigned = assignments(args.gpu_uuids)
    need(checksum(args.recovery) == args.recovery_sha256, 'Recovery receipt differs from workstation digest')
    recovery = read(args.recovery)
    need(recovery['kind'] == 'full_local_1a_recovery' and recovery['c1_attempt'] == args.attempt and
         recovery['receiving_host'].split('.')[0] != 'user-G5500-V7' and recovery['program_sha256'] == program_id() and
         recovery['parent_1a'] == parent_1a(recovery['parent_1a']['attempt']), 'Wrong 1A recovery, server parent or staged C1 code')
    need(checksum(args.control_report) == CONTROL_REPORT, 'Historical +O report is not the verified archive result')
    historical = read(args.control_report)
    controls = {}
    for fold in FOLDS:
        c = SEALED.parent/'runs'/fold
        controls[fold] = checksum(c/'summary.json')
        need(controls[fold] == historical['queue_folds'][fold]['summary_sha256'] and
             checksum(c/'training.json') == read(c/'summary.json')['evidence_sha256']['training.json'] and
             checksum(c/'snap/ours_stage_00_CW.pth') == read(c/'training.json')['checkpoints']['ours_stage_00_CW.pth'],
             'Missing/changed fold-local historical CW control: ' + fold)
    base = Path.cwd()/'results'/SCOPE
    need(base.resolve() == base and (base.parent).stat().st_dev == SEALED.stat().st_dev, 'Use separate results/visual_freeze on /data')
    base.mkdir(exist_ok=True)
    need(base.stat().st_dev == SEALED.stat().st_dev, 'C1 results must be on the donor /data filesystem')
    root = base/args.attempt
    b = budget(args.budget)
    marker = dict(scope=SCOPE, method=METHOD, attempt=args.attempt, input_manifest=PIN, program_sha256=program_id(),
                  parent_1a=recovery, recovery_sha256=args.recovery_sha256, control_report_sha256=CONTROL_REPORT,
                  assigned=assigned, budget=b)
    with ExitStack() as stack:
        locks = []
        for key in ('batch', *sorted(assigned.values())):
            lock = stack.enter_context((base/(key+'.lock')).open('a+b'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock.fileno())
        need(not root.exists(), 'Existing C1 attempt; do not resume, overwrite or mix folds')
        before = admissions(assigned, args.attempt, resources(base, b, reserved=0))
        # Protect the next serial ER campaign even against an underestimated C1 write. This unnamed reservation
        # is released on last close (including interrupted controller/worker exits), never by deleting prior results.
        reserve = stack.enter_context(tempfile.TemporaryFile(dir=base))
        os.posix_fallocate(reserve.fileno(), 0, b['er_reserve_bytes'])
        inherited = (*locks, reserve.fileno())
        root.mkdir()
        publish(root/'attempt.json', marker)
        for fold in FOLDS:
            out = root/fold
            out.mkdir()
            for name in ('cache', 'inputs'):
                (out/name).mkdir()
            publish(out/'admission.json', before[fold])
            donor = p.materialize(SEALED, out/'inputs', fold)
            publish(out/'population.json', dict(identity=marker, profile=profile(p, fold), fold=fold,
                    dimensions=donor['dimensions'], input_sha256=donor['input_sha256'], readiness_sha256=p.READINESS_SHA,
                    control_summary_sha256=controls[fold]))
        # No worker is spawned until *all five* devices, RAM and remaining space pass the same fresh snapshot.
        final = admissions(assigned, args.attempt, resources(base, b, reserved=b['er_reserve_bytes']))
        for fold in FOLDS:
            publish(root/fold/'launch-admission.json', final[fold])
        with ThreadPoolExecutor(max_workers=len(FOLDS)) as pool:
            jobs = [pool.submit(run_fold, root, f, assigned[f], inherited) for f in FOLDS]
            outcomes = [job.result() for job in jobs]
        publish(root/'exit.json', dict(status='completed' if all(outcomes) else 'failed', attempt=args.attempt,
                                       fold_exit_sha256={f: checksum(root/f/'exit.json') for f in FOLDS}))
        need(all(outcomes), 'Incomplete C1 attempt; retain it and inspect phase logs')
    print('PHASES_COMPLETE', root, 'Recover and verify the paired report locally; not yet a scientific result.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    plan = sub.add_parser('plan', help='Read-only dry-run; no allocation, SSH, result writes or workers')
    plan.add_argument('--assets', type=Path, help='Optional: authenticate donor and display native profiles')
    plan.add_argument('--budget', type=Path, help='Optional: evaluate documented capacity bounds without admitting a batch')
    rec = sub.add_parser('recover-1a', help='Verify fully collected 1A locally and emit its C1-specific recovery receipt')
    rec.add_argument('--after-1a', required=True)
    run = sub.add_parser('launch', help='Operator only; explicit foreground five-fold launch (not a dry-run)')
    for command in (rec, run):
        command.add_argument('--attempt', required=True, type=attempt_id)
    run.add_argument('--recovery', type=Path, required=True)
    run.add_argument('--recovery-sha256', required=True, help='Digest printed on the receiving workstation')
    run.add_argument('--control-report', type=Path, required=True)
    run.add_argument('--budget', type=Path, required=True)
    run.add_argument('--gpu-uuids', nargs=5, required=True, metavar='UUID', help='Explicit assignments in G0..G4 order')
    args = parser.parse_args()
    os.umask(0o077)
    if args.cmd == 'plan':
        desc = dict(kind='plan_only', training_started=False, scope=SCOPE, method=METHOD, folds=FOLDS,
                    tasks='CW TN TC DL DB DC DO CH'.split(), seed=6666, lr=.001, rank=8, alpha=16,
                    policies=['hard', 'cal'], required_available_ram_gib=248, minimum_free_disk_gib=95,
                    budget_policy='40 GiB ER retained + >=8 ER transient + 17 headroom + 5 * (>=3 retained + >=3 transient) GiB; reviewed bounds required')
        if args.budget:
            desc['budget'] = budget(args.budget)
        if args.assets:
            p = dependencies(args.assets)
            desc['profiles'] = {f: profile(p, f) for f in FOLDS}
        print(json.dumps(desc, indent=2))
    elif args.cmd == 'recover-1a':
        recover(args)
    else:
        launch(args)


if __name__ == '__main__':
    main()
