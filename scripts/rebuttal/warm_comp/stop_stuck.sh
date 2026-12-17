#!/usr/bin/env bash
# Operator workstation only. No PID, host or attempt overrides.
set -euo pipefail
(( $# == 0 )) || { echo "Usage: bash $0" >&2; exit 2; }
exec ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none \
  user@165.132.172.62 '/data/midori/ours-xattn-o-comp-6666-v1/payload/python/bin/python3.10 -I -B -u -' <<'PY'
import os
from pathlib import Path
import pwd
import signal
import socket
import subprocess
import time

attempt = 'warm6666-20261202T030444Z'
base = Path('/data/midori')
root = base / 'results/rebuttal_experiments/task1a_warm_comp' / attempt
science = base / ('rebuttal-code-' + attempt) / 'science.py'
assets = base / 'ours-xattn-o-comp-6666-v1/payload'
python = assets / 'python/bin/python3.10'
# Exact fold, NVML UUID, GPU worker PID and torchrun parent from the incident.
targets = (
    ('G0', 'GPU-7576b72d-45ba-6626-5ca6-98d6a1601aef', 3538510, 3538477),
    ('G1', 'GPU-390c7168-55ac-a06e-e6c4-de73ff48f5bc', 3538507, 3538476),
    ('G2', 'GPU-001d9561-a1f8-99cb-3d38-f0e4cb0f881b', 3538504, 3538475),
    ('G3', 'GPU-5c6241e6-eb1d-8527-adff-9e1d72b33ab8', 3538502, 3538474),
    ('G4', 'GPU-e8f48b34-585f-ac6a-7e14-5cb99caed4cc', 3538500, 3538473),
)


def require(ok, message):
    if not ok:
        raise SystemExit('REFUSED: ' + message)


def gpu_contexts():
    output = subprocess.check_output(['/usr/bin/nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader,nounits'], timeout=10, text=True)
    rows = set()
    for line in output.splitlines():
        if not line.strip():
            continue
        uuid, pid = map(str.strip, line.split(','))
        rows.add((uuid, int(pid)))
    return rows


def authenticate(pid, argv, cwd, log):
    proc = Path('/proc') / str(pid)
    status = dict(line.split(':', 1) for line in (proc / 'status').read_text().splitlines() if ':' in line)
    require([int(x) for x in status['Uid'].split()] == [os.getuid()] * 4, f'PID {pid} UID mismatch')
    require((proc / 'exe').samefile(python), f'PID {pid} interpreter mismatch')
    require((proc / 'cmdline').read_bytes().split(b'\0') == [os.fsencode(x) for x in argv] + [b''],
            f'PID {pid} command/attempt/phase mismatch')
    require((proc / 'cwd').readlink() == cwd and (proc / 'fd/1').samefile(log),
            f'PID {pid} working directory or output log mismatch')
    return int(status['PPid'])


require(socket.gethostname().split('.')[0] == 'user-G5500-V7' and os.getuid() == os.geteuid() != 0
        and pwd.getpwuid(os.getuid()).pw_name == 'user', 'ordinary SCLAB3 user only')
require(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'), 'kernel/Python pidfd support required')
# Pin process identities before inspecting /proc; never signal a numeric PID, a group or a worker.
pidfds = {}
for _, _, worker, parent in targets:
    for pid in (worker, parent):
        try:
            pidfds[pid] = os.pidfd_open(pid)
        except ProcessLookupError:
            pass
contexts = gpu_contexts()
for fold, uuid, worker, parent in targets:
    gpu = {dev for dev, pid in contexts if pid == worker}
    require(not any(pid == parent for _, pid in contexts), f'{fold} unexpected GPU parent context')
    if worker not in pidfds and parent not in pidfds:
        require(not gpu, f'{fold} missing PID but GPU context remains')
        print(f'{fold}: original PIDs absent')
        continue
    require(worker in pidfds and parent in pidfds and gpu == {uuid}, f'{fold} incomplete or mismatched pair/GPU')
    out = root / fold
    log = out / 'train.log'
    with log.open('rb') as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 512))
        require(stream.read().rstrip().endswith(b'OSError: AF_UNIX path too long'), f'{fold} failure log changed')
    job = [science, 'train', assets, out, fold]
    authenticate(parent, [python, '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                          '--nproc_per_node=1', '--', *job], out, log)
    ppid = authenticate(worker, [python, '-u', *job], out / 'inputs/native', log)
    require(ppid == parent and os.getsid(worker) == os.getpgid(worker) == worker,
            f'{fold} worker parent or private process group mismatch')
    print(f'{fold}: confirmed worker {worker} on {uuid}, torchrun {parent}, {log}')

# Only after every fold passed. torchrun handles its private worker group on SIGTERM.
for fold, _, _, parent in targets:
    if parent in pidfds:
        try:
            signal.pidfd_send_signal(pidfds[parent], signal.SIGTERM)
            print(f'{fold}: sent TERM to torchrun {parent}')
        except ProcessLookupError:
            print(f'{fold}: torchrun already exited')

pids = {pid for _, _, worker, parent in targets for pid in (worker, parent)}
deadline = time.monotonic() + 90
while True:
    remaining = sorted(pid for pid in pids if Path(f'/proc/{pid}').exists())
    contexts = gpu_contexts()
    held = sorted((dev, pid) for dev, pid in contexts if pid in pids)
    if not remaining and not held:
        break
    if time.monotonic() >= deadline:
        raise SystemExit(f'STOP INCOMPLETE: PIDs {remaining}, target contexts {held}; no further signal sent')
    time.sleep(1)
other = sorted((dev, pid) for dev, pid in contexts if dev in {row[1] for row in targets})
print(f'STOPPED {attempt}: all 10 PIDs absent; no target GPU context. Other compute contexts on these GPUs: {other}')
PY
