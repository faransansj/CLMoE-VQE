"""Seal the locally materialized input tree. No remote operations or model training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from wire import inventory, meta, need, sha

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = REPO/'artifacts/sclab3/xattn-o-comp'
ROOT = ART/'payload'
STD = REPO/'artifacts/yonsei-dc1/xattn-o-lr1e3-20261127'
PIN = '07b881ad52ece70bd6bab650e7692b8d59ac8c74625294fb090c8dbe64057062'


def verify_inputs():
    rd=STD/'readiness-nextqa.json'; need(sha(rd)==PIN,'original readiness mismatch')
    ready=json.loads(rd.read_text()); code=ROOT/'sources/nextqa'
    expected={**{code/k:v for k,v in ready['files_sha256'].items()}, **{ROOT/'model'/k:v for k,v in ready['model_files_sha256'].items()}}
    data_files=0
    for name,record in ready['inputs'].items():
        p=Path(name)
        for key,target in [('datasets','datasets'),('nltk_data','resources/nltk')]:
            if p.is_relative_to(ready[key]):
                new=ROOT/target/p.relative_to(ready[key]); expected[new]=record['sha256']; data_files+=1
                need(new.stat().st_size==record['size'],'size: '+str(new))
    need(data_files==35 and len(ready['files_sha256'])==74,'missing frozen source or read inputs')
    for path,want in expected.items(): need(path.is_file() and not path.is_symlink() and sha(path)==want,'frozen input mismatch: '+str(path))
    for n,key,target in [('datasets','datasets','../../datasets'),('models/t5-base','model','../../../model')]:
        p=code/n; need(p.is_symlink() and os.readlink(p) in (ready[key],target),'unexpected source link: '+n)
        if os.readlink(p)!=target:
            p.unlink(); p.symlink_to(target)
    return ready


def validate_env():
    py=ROOT/'python/bin/python3.10'; p=ROOT/'python/lib/python3.10/site-packages'
    # Move aside the portable interpreter's small bundled installer; match the native venv's exact distribution set.
    if not p.is_symlink():
        p.rename(ROOT/'python/base-site-inactive'); p.symlink_to('../../../site')
    need(p.resolve(strict=True)==ROOT/'site','unexpected interpreter site')
    ef=sorted(json.loads((STD/'runs/A-NQA-STD/provenance.json').read_text())['env_freeze'])
    snippet="""import sys,platform,json,importlib.metadata as m
import torch,torchvision,transformers,h5py,pandas,nltk,sentencepiece
assert platform.python_version()=='3.10.21' and torch.__version__=='2.2.2+cu121' and torch.version.cuda=='12.1'
assert torch.tensor([2]).sum().item()==2 and transformers.__version__=='4.30.2'
print(json.dumps(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))"""
    env={k:os.environ[k] for k in ('NIX_LD','NIX_LD_LIBRARY_PATH') if k in os.environ}
    env.update(PATH='/usr/bin:/bin',HOME=str(ROOT),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
    result=subprocess.check_output([str(py),'-IB','-c',snippet],env=env,text=True)
    need(json.loads(result)==ef,'frozen package inventory differs')
    interp=subprocess.check_output(['readelf','-l',str(py)],text=True)
    need('/lib64/ld-linux-x86-64.so.2' in interp and '/nix/store' not in interp,'non-portable ELF interpreter')
    return ef


def stage_code():
    listed=(HERE/'runtime-files.txt').read_text().splitlines()
    names=[line.strip() for line in listed if line.strip() and not line.startswith('#')]
    names += [str((HERE/f).relative_to(REPO)) for f in ('allocation.py','dispatch.py','wire.py','receiver.py','operator_cli.py')]
    names += ['scripts/sclab3/xattn_o_v1/preflight.py']
    need(str((HERE/'campaign.py').relative_to(REPO)) in names,'no science entrypoint')
    for n in names:
        src=REPO/n; dest=ROOT/n
        need(not Path(n).is_absolute() and '..' not in Path(n).parts and src.is_file() and src.resolve().is_relative_to(REPO),'invalid runtime file: '+n)
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dest)
    return names


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--assets-only',action='store_true'); args=p.parse_args()
    verify_inputs(); packages=validate_env(); print(f'Frozen data, source, model and CPython/{len(packages)}-package imports verified.',flush=True)
    if args.assets_only: return
    names=stage_code(); tops={'python','site','sources','resources','datasets','model',*(Path(n).parts[0] for n in names)}
    entries=inventory(ROOT,tops); science={n for n in entries if Path(n).parts[0] not in {'python','site','sources','resources','datasets','model'}}
    need(science==set(names),'unexpected staged scientific file')
    prior=sum(p.stat().st_size for p in (STD/'runs').rglob('*') if p.is_file())
    # Full eight-stage standard snapshots + all native outputs; paired scoring, private per-fold source and scratch margin.
    budget=max(3*(1<<30),4*prior+(1<<30))
    data=dict(schema='ours-comp-payload-v1',readiness_sha256=PIN,prior_run_bytes=prior,fold_budget=budget,packages=packages,entries=entries)
    manifest=ART/'manifest.json'; manifest.write_bytes(meta(data)); print('Payload sealed:',len(entries),'entries;',sum(x.get('bytes',0) for x in entries.values()),'bytes;',sha(manifest))


if __name__=='__main__': main()
