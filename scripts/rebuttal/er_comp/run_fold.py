"""One operator-invoked Task 1B fold; never submit or choose a free GPU."""
import argparse
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import subprocess
import sys

from er_site import FOLDS, HERE, SCOPE, SOURCE, SOURCE_SHA, dump, need, read, sha


def parent_receipt(path, base):
    need(path.name == 'summary.json' and path.parent.parent == base/'task1a_warm_comp', 'Need 1A summary in this result tree')
    d = read(path)
    need(d.get('status') == 'verified' and d.get('scope') == 'task1a_warm_comp' and d.get('method') == 'warm_qv' and
         d.get('input_manifest') == '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33' and
         set(d['folds']) == set(FOLDS), '1A incomplete or incompatible; do not start ER')
    for fold in FOLDS:
        need(sha(path.parent/fold/'fold.json') == d['folds'][fold]['certificate_sha256'], 'Changed 1A fold: '+fold)
    return {'path':str(path.relative_to(base)), 'sha256':sha(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold', choices=FOLDS); p.add_argument('--attempt', required=True)
    p.add_argument('--assets', type=Path, required=True); p.add_argument('--results', type=Path, required=True)
    p.add_argument('--after-1a', type=Path, required=True); p.add_argument('--gpu-uuid', required=True)
    args = p.parse_args()
    need(socket.gethostname().split('.')[0]=='user-G5500-V7' and pwd.getpwuid(os.geteuid()).pw_name=='user', 'Ordinary SCLAB3 operator only')
    need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', args.attempt), 'Invalid attempt name')
    need(re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}',args.gpu_uuid), 'One assigned GPU UUID required')
    assets = args.assets.resolve(strict=True); base = args.results.resolve(strict=True)
    need(base.name=='rebuttal_experiments' and base.parent.name=='results', 'Use results/rebuttal_experiments')
    parent = parent_receipt(args.after_1a.resolve(strict=True), base)
    need(sha(SOURCE)==SOURCE_SHA, 'Wrong ER implementation')
    need(assets == Path('/data/midori/ours-xattn-o-comp-6666-v1/payload') and
         base.stat().st_dev == assets.stat().st_dev and not base.is_relative_to(assets.parent), 'Need separate /data results outside historical bundle')
    need(sha(assets.parent/'control/manifest.json') == '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33', 'Use the sealed prior SCLAB3 payload, read-only')
    need(shutil.disk_usage(base).free >= 25 * 2**30, 'Need 8 GiB per fold plus 17 GiB headroom (serial folds)')
    mem = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    need(int(mem['MemAvailable'].split()[0])*1024 >= 56 * 2**30, 'Require 48 GiB available RAM plus 8 GiB headroom; run serially')
    sys.path[:0] = [str(assets/'scripts/sclab3/xattn_o_comp'),str(assets/'scripts/sclab3/xattn_o_v1')]
    from preflight import check
    import allocation
    allocation.CAMPAIGN = SCOPE + '-' + args.attempt
    allocation.RECEIPT = Path('/run') / (allocation.CAMPAIGN + '-allocation.json')
    inventory = check(receipt=allocation.accepted)
    uuid = args.gpu_uuid
    need(any(g['uuid']==uuid for g in inventory.get('idle_l40s',[])), 'Assigned L40S not admitted: '+str(inventory))
    os.umask(0o077)
    out = base/SCOPE/args.attempt/args.fold
    out.mkdir(parents=True,exist_ok=False)
    for n in ('cache','tmp'):
        (out/n).mkdir()
    trainer = out/'er_native.py'
    subprocess.run(['patch','--batch','--fuzz=0','--no-backup-if-mismatch','--output',str(trainer),str(SOURCE),str(HERE/'sclab3.patch')], cwd=out,check=True)
    dump(out/'admission.json', dict(scope=SCOPE, parent_1A=parent, attempt=args.attempt, fold=args.fold,
         gpu_uuid=args.gpu_uuid, gpu_inventory=inventory, trainer_sha256=sha(trainer)))
    tools = assets/'scripts/yonsei_dc1'
    # Sealed sibling interpreter and scientific helpers; all mutable state is private to this fold.
    env = dict(HOME=str(out/'cache'),PATH=str(assets/'python/bin')+':/usr/bin:/bin',LC_ALL='C.UTF-8',
               ER_ASSETS=str(assets),PYTHONPATH=os.pathsep.join(map(str,[HERE, tools/'ours',tools])),
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               TMPDIR=str(out/'tmp'), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               WANDB_MODE='disabled', PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               TOKENIZERS_PARALLELISM='false')
    cmd = [str(assets/'python/bin/python3.10'),'-B','-m','torch.distributed.run','--standalone','--nnodes=1',
           '--nproc_per_node=1','--',str(trainer),'ER','nextqa',args.fold,str(out)]
    with (out/'train.log').open('x') as log:
        proc = subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    dump(out/'exit.json',dict(returncode=proc.returncode, argv=cmd))
    if proc.returncode:
        raise SystemExit(proc.returncode)
    need((out/'complete.json').is_file(), 'Worker exited without complete.json')
    print('ER_FOLD_TRAINED',out,'; run compare.py after all five folds')


if __name__ == '__main__':
    main()
