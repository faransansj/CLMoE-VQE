"""Run B's train and eval launch prefixes together on one CPU host (no Slurm/GPU)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/yonsei_dc1/ours'))
from run_b_eval import generation_command
from run_b_stage import b_torchrun


def worker(root, group):
    from datetime import timedelta
    import torch
    import torch.distributed as dist

    dist.init_process_group('gloo', timeout=timedelta(seconds=90))
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2 and rank == int(os.environ['LOCAL_RANK'])
        value = 100 if group == 'long' else 10

        def reduce():
            tensor = torch.tensor(value + rank)
            dist.all_reduce(tensor)
            assert tensor.item() == 2 * value + 1

        reduce()
        if rank == 0:
            (root / group).write_text(json.dumps([os.environ['TORCHELASTIC_RUN_ID'], os.environ['MASTER_PORT']]))
            if group == 'long':
                deadline = time.monotonic() + 90
                while not (root / 'short-exited').exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError('short group did not exit')
                    time.sleep(0.1)
        reduce()  # Long group must still communicate after the short launcher shuts down.
    finally:
        dist.destroy_process_group()


def test_collocated_b_launchers(tmp_path):
    train = b_torchrun(sys.executable)
    evaluation = generation_command(sys.executable, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, 'vanilla')
    evaluation = evaluation[:evaluation.index(str(tmp_path / 'run_llava_generator.py'))]
    for command in (train, evaluation):
        assert '--standalone' not in command
        assert {'--nnodes=1', '--nproc_per_node=2', '--rdzv-backend=c10d', '--rdzv-endpoint=localhost:0'} <= set(command)
    env = {**os.environ, 'GLOO_SOCKET_IFNAME': 'lo', 'OMP_NUM_THREADS': '1'}
    processes = []
    try:
        def start(command, group):
            process = subprocess.Popen([*command, __file__, str(tmp_path), group], env=env)
            processes.append(process)
            return process

        long = start(train, 'long')
        deadline = time.monotonic() + 90
        while not (tmp_path / 'long').exists():
            assert long.poll() is None, 'long launcher exited before its first collective'
            assert time.monotonic() < deadline, 'long group did not initialize'
            time.sleep(0.1)
        assert start(evaluation, 'short').wait(timeout=90) == 0
        (tmp_path / 'short-exited').touch()
        assert long.wait(timeout=90) == 0
        long_id, long_port = json.loads((tmp_path / 'long').read_text())
        short_id, short_port = json.loads((tmp_path / 'short').read_text())
        assert long_id != short_id and long_port != short_port
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    worker(Path(sys.argv[1]), sys.argv[2])
