#!/usr/bin/env python3
"""Run one authorized evaluation cell, serially, with a fresh admission and log."""
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys

from bank import RESULTS, ROOT, require, save
from evaluate import arguments


def main():
    a = arguments(); require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',a.attempt), 'Invalid attempt identifier')
    sys.path.insert(0, str(ROOT/'scripts/rebuttal/standard'))
    from standard import admit, host
    host(); os.umask(0o077)
    u = os.environ['CUDA_VISIBLE_DEVICES']; task = 'task'+a.phase
    stem = RESULTS/task/a.attempt/a.dataset
    require(stem.resolve() == stem and not (stem/a.method).exists(), 'Use a private /data checkout and fresh result cell')
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS/('standard-'+u+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        admitted = admit(task+'-'+a.attempt)
        logs = stem/(a.method+'.launch'); logs.mkdir(parents=True, exist_ok=False)
        save(logs/'admission.json', admitted)
        env = dict(os.environ, HOME=str(logs), TMPDIR=str(logs), XDG_CACHE_HOME=str(logs), TORCH_HOME=str(logs/'torch'),
                   CUDA_CACHE_PATH=str(logs/'cuda'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                   PYTHONNOUSERSITE='1', PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        env.pop('PYTHONPATH', None)
        cmd = [sys.executable,'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=1','--max_restarts=0',
               '--',str(Path(__file__).with_name('evaluate.py')), *sys.argv[1:]]
        with (logs/'worker.log').open('x') as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        with (logs/'verification.jsonl').open('x') as f:
            subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('verify.py')),'--receipt',str(stem/a.method)],stdout=f,check=True)
    print('VERIFIED', stem/a.method/'summary.json')


if __name__ == '__main__':
    main()
