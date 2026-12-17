#!/usr/bin/env python3
"""Allocated-only NCCL correctness diagnostic; never changes GPU visibility.

Run via probe_distributed.sbatch. Each independent case retains per-rank
pre-collective evidence, NCCL logs, and a final report even on launcher failure.
Transport contrasts are diagnostic, not automatic training configuration.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def mapped_libraries():
    return sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                   if '/' in line and any(s in line for s in ('libcuda', 'libnccl', 'libtorch', 'libcudnn'))})


def worker(args):
    import torch
    import torch.distributed as dist
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    report = {'ok': False, 'rank': rank, 'local_rank': local, 'world_size': world,
              'hostname': socket.gethostname(), 'pid': os.getpid(), 'torch': torch.__version__,
              'cuda_runtime': torch.version.cuda, 'nccl': torch.cuda.nccl.version(),
              'environment': {k: v for k, v in os.environ.items() if k.startswith(('CUDA', 'NCCL', 'SLURM', 'LD_', 'LOCAL_', 'RANK', 'WORLD'))},
              'operations': []}
    path = args.output / f'rank-{rank}.json'
    save(path, report)
    try:
        if world != args.gpus or torch.cuda.device_count() != world:
            raise RuntimeError('allocation/visible GPU/world-size mismatch')
        torch.cuda.set_device(local)
        report.update(current_device=torch.cuda.current_device(),
                      visible_devices=[str(torch.cuda.get_device_properties(i)) for i in range(world)],
                      peer_access=[torch.cuda.can_device_access_peer(local, i) if i != local else None for i in range(world)])
        # Local CUDA computation must finish before blaming any transport.
        x = torch.arange(4096, device='cuda', dtype=torch.float32)
        if not torch.equal(x + 1, torch.arange(1, 4097, device='cuda', dtype=torch.float32)):
            raise RuntimeError('local GPU arithmetic mismatch')
        torch.cuda.synchronize()
        report['local_cuda_ok'] = True
        report['libraries_before'] = mapped_libraries()
        save(path, report)
        dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=60))
        operations = ['broadcast', 'allgather'] if args.first == 'broadcast' else ['allgather', 'broadcast']
        for size in (1, 1024, 1048576):
            for op in operations:
                started = time.monotonic()
                if op == 'broadcast':
                    for src in range(world):
                        tensor = torch.full((size,), float(rank + 1), device='cuda')
                        dist.broadcast(tensor, src=src)
                        if not torch.all(tensor == float(src + 1)).item():
                            raise RuntimeError(f'broadcast mismatch src={src}')
                else:
                    tensor = torch.full((size,), float(rank + 1), device='cuda')
                    gathered = [torch.empty_like(tensor) for _ in range(world)]
                    dist.all_gather(gathered, tensor)
                    if not all(torch.all(value == float(i + 1)).item() for i, value in enumerate(gathered)):
                        raise RuntimeError('allgather rank contents mismatch')
                torch.cuda.synchronize()
                report['operations'].append({'operation': op, 'elements': size, 'seconds': time.monotonic() - started, 'correct': True})
                save(path, report)
        dist.barrier(device_ids=[local])
        report['ok'] = True
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        report['libraries_after'] = mapped_libraries()
        save(path, report)
    dist.destroy_process_group()


def coordinator(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('must run inside an allocated sbatch job')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'diagnostic_only': True, 'job_id': os.environ['SLURM_JOB_ID'],
              'hostname': socket.gethostname(), 'gpus': args.gpus,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'environment': dict(os.environ), 'cases': []}
    for label, command in [('gpu_inventory', ['nvidia-smi', '-q']), ('topology', ['nvidia-smi', 'topo', '-m']),
                           ('p2p_read', ['nvidia-smi', 'topo', '-p2p', 'r']), ('shared_memory', ['df', '-h', '/dev/shm'])]:
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        report[label] = {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    save(args.output / 'report.json', report)
    for case in args.cases.split(','):
        changes = {'baseline': {}, 'p2p-off': {'NCCL_P2P_DISABLE': '1'},
                   'shm-off': {'NCCL_SHM_DISABLE': '1'}, 'ib-off': {'NCCL_IB_DISABLE': '1'}}[case]
        case_dir = args.output / case
        case_dir.mkdir()
        environment = os.environ.copy()
        environment.update(NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,ENV,GRAPH,P2P,SHM,NET,COLL',
                           NCCL_DEBUG_FILE=str(case_dir / 'nccl.%h.%p.log'), NCCL_ASYNC_ERROR_HANDLING='1')
        environment.update(changes)
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   f'--nproc_per_node={args.gpus}', str(Path(__file__).resolve()), '--worker',
                   '--output', str(case_dir), '--gpus', str(args.gpus), '--first', args.first]
        started = time.monotonic()
        with (case_dir / 'launcher.log').open('w') as log:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                returncode = 124
        ranks = [json.loads(p.read_text()) for p in sorted(case_dir.glob('rank-*.json'))]
        report['cases'].append({'case': case, 'changes': changes, 'command': command, 'returncode': returncode,
                                'seconds': time.monotonic() - started, 'ranks': ranks,
                                'ok': returncode == 0 and len(ranks) == args.gpus and all(r.get('ok') for r in ranks)})
        save(args.output / 'report.json', report)
    report['all_cases_pass'] = all(case['ok'] for case in report['cases'])
    report['artifacts'] = {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(args.output.rglob('*')) if p.is_file() and p.name != 'report.json'}
    save(args.output / 'report.json', report)
    print(json.dumps({'report': str(args.output / 'report.json'), 'outcomes': [(c['case'], c['ok']) for c in report['cases']]}), flush=True)
    return 0 if report['all_cases_pass'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(2, 4), required=True)
    parser.add_argument('--cases', default='baseline')
    parser.add_argument('--first', choices=('broadcast', 'allgather'), default='broadcast')
    parser.add_argument('--worker', action='store_true')
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        raise SystemExit(coordinator(options))
