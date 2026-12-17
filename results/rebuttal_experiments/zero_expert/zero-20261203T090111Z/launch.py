"""Operator-side single bank/fold process; no training, install or checkpoint writes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DATA = Path('/data/midori')
DONOR = DATA / 'ours-xattn-o-comp-6666-v1'
ASSETS = DONOR / 'payload'
WARM = 'warm6666-20261202T111617Z'
FOLDS = tuple(f'G{i}' for i in range(5))


def reference(bank, fold):
    if bank == 'qv':
        return DATA / 'results/rebuttal_experiments/task1a_warm_comp' / WARM / fold
    return DONOR / 'runs' / fold


def device_report(uuid):
    from preflight import check, _observed_owner

    display_pids = []

    def assigned_display(device, pid):
        # Sealed preflight calls this only for a small graphics-only gnome-shell
        # context whose /proc/exe was unreadable, never for unknown or compute jobs.
        if device != uuid or _observed_owner(str(pid)) != 'gdm':
            return False
        display_pids.append(pid)
        return True

    report = check(receipt=assigned_display)
    report.update(operator_assigned_uuid=uuid, gdm_display_pids_without_exe_check=display_pids)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bank', choices=('qv', 'qvo'))
    ap.add_argument('fold', choices=FOLDS)
    args = ap.parse_args()
    os.umask(0o077)
    if HERE.parent != DATA or not re.fullmatch(r'zero-[0-9]{8}T[0-9]{6}Z', HERE.name):
        raise ValueError('Run from the fresh /data/midori/zero-<UTC> staging directory')
    subprocess.run(['sha256sum', '--check', '--strict', '--status', 'SHA256SUMS'], cwd=HERE, check=True)
    sys.path[:0] = [str(ASSETS / 'scripts/sclab3' / name) for name in ('xattn_o_comp', 'xattn_o_v1')]
    from campaign import assigned_host
    assigned_host()
    if Path(sys.executable).resolve() != (ASSETS/'python/bin/python3.10').resolve(strict=True):
        raise ValueError('Require sealed interpreter')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    ref = reference(args.bank, args.fold)
    out = HERE / 'results' / args.bank / args.fold
    log = out.with_suffix('.log')
    if out.exists() or log.exists():
        raise FileExistsError(f'Preserve existing output/log: {out}')
    with (HERE / (uuid + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = device_report(uuid)
        if uuid not in {x['uuid'] for x in report.get('idle_l40s', [])}:
            raise RuntimeError('Assigned UUID not admitted: ' + json.dumps(report))
        ram = next(int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        if ram < 56 * 2**30 or report['free_bytes'] < 20 * 2**30:
            raise RuntimeError('Require 56 GiB available RAM and 20 GiB disk before launch')
        out.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x', buffering=1) as stream:
            # Keep the IPC path short; the long historical attempt paths exceed AF_UNIX limits.
            tmp = Path(tempfile.mkdtemp(prefix='ze-', dir=DATA))
            env = dict(PATH=str(ASSETS/'python/bin') + ':/usr/bin:/bin', HOME=str(tmp), TMPDIR=str(tmp),
                       XDG_CACHE_HOME=str(tmp), CUDA_CACHE_PATH=str(tmp/'cuda'), TORCH_HOME=str(tmp/'torch'),
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       NLTK_DATA=str(ASSETS/'resources/nltk'), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       PYTHONHASHSEED='0', LC_ALL='C.UTF-8', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=uuid,
                       MKL_NUM_THREADS='4', OMP_NUM_THREADS='4')
            cmd = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1', '--',
                   str(HERE/'worker.py'), '--assets', str(ASSETS), '--bank', args.bank, '--fold', args.fold,
                   '--reference', str(ref), '--checkpoint', str(ref/'snap/ours_stage_07_CH.pth'), '--out', str(out)]
            print(json.dumps(dict(command=cmd, tmp=str(tmp), admission=report, available_ram=ram)), file=stream)
            print(f'{args.bank}/{args.fold}: {log}', flush=True)
            subprocess.run(cmd, cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
