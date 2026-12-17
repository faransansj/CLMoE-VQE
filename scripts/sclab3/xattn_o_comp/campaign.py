"""Run one authorized native composition fold, or collect five complete folds."""
import argparse
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import sys

from protocol import EVIDENCE, FOLDS, METHOD, aggregate, cells_from, materialize, publish, read, require, sha


def assigned_host():
    require(socket.gethostname().split('.')[0] == 'user-G5500-V7' and pwd.getpwuid(os.geteuid()).pw_name == 'user',
            'Full folds require the authorized ordinary SCLAB3 user/host')
    require(re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', os.environ.get('CUDA_VISIBLE_DEVICES','')),
            'Operator must assign exactly one freshly checked GPU UUID')
    require(sys.flags.optimize == 0, 'Optimized Python is not an audited runtime')


def run_fold(assets, out, fold):
    assigned_host()
    require(Path(sys.executable).resolve() == (assets/'python/bin/python3.10').resolve(strict=True), 'Use the staged Python')
    out.mkdir(parents=True,exist_ok=False)
    manifest = materialize(assets,out,fold)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONHASHSEED='0',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    env.pop('PYTHONPATH', None)
    # Independent OS processes: no training model, optimizer, RNG or evaluator state crosses phases.
    for phase in ('train','validate','test'):
        argv = [sys.executable,'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=1','--',
                str(Path(__file__).resolve()),'_worker',fold,'--assets',str(assets),'--output',str(out),'--phase',phase]
        print('Starting',fold,phase,flush=True)
        with (out/(phase+'.log')).open('x') as log:
            subprocess.run(argv,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    evaluation = read(out/'evaluation.json')
    strict = read(out/'strict-reload.json')
    require(evaluation['fold'] == fold and evaluation['strict_hard_stage_parity'] and strict['exact'], 'Incomplete strict parity')
    publish(out/'summary.json',dict(campaign=METHOD,fold=fold,gate='passed',profile=manifest['profile'],dimensions=manifest['dimensions'],
            evidence_sha256={name:sha(out/name) for name in EVIDENCE},cells=cells_from(evaluation['matrices'])))
    print('FOLD_GATE_PASSED',fold,out/'summary.json',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    for cmd in ('materialize','fold','_worker'):
        s = sub.add_parser(cmd); s.add_argument('fold',choices=FOLDS)
        s.add_argument('--assets',type=Path,required=True); s.add_argument('--output',type=Path,required=True)
        if cmd == '_worker': s.add_argument('--phase',choices=('train','validate','test'),required=True)
    s = sub.add_parser('aggregate'); s.add_argument('--folds-root',type=Path,required=True); s.add_argument('--output',type=Path,required=True)
    a = p.parse_args(); out = a.output.resolve()
    if a.command == 'aggregate':
        publish(out,aggregate(a.folds_root.resolve(strict=True)))
        print('AGGREGATE_GATE_PASSED',out,flush=True)
        return
    assets = a.assets.resolve(strict=True)
    if a.command == 'materialize':
        out.mkdir(parents=True,exist_ok=False); materialize(assets,out,a.fold)
    elif a.command == 'fold':
        run_fold(assets,out,a.fold)
    else:
        assigned_host()
        from worker import run
        run(a.phase,assets,out,a.fold)


if __name__ == '__main__':
    main()
