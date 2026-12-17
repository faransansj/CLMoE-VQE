"""One terminal/password invocation: launch | status | continue | fetch [new-result.tar.gz]."""
import argparse
import base64
import hashlib
import os
import json
from pathlib import Path
import shlex
import shutil
import tempfile
import subprocess
import sys
import zlib

from wire import need, send

HERE=Path(__file__).resolve().parent
ART=HERE.parents[2]/'artifacts/sclab3/xattn-o-comp'
TARGET='user@165.132.172.62'
SSH=['ssh','-F','/dev/null','-T','-x','-a','-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','ControlPath=none','-o','IdentitiesOnly=yes','-o','PreferredAuthentications=keyboard-interactive,password','-o','ConnectTimeout=15','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=4',TARGET]


def bootstrap(mode,header):
    sources={name:p.read_text() for name,p in [('preflight',HERE.parent/'xattn_o_v1/preflight.py'),*[(n,HERE/(n+'.py')) for n in ('allocation','wire','dispatch','receiver')]]}
    encoded=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode()
    return ("import base64,json,sys,types,zlib\n"
            f"for n,s in json.loads(zlib.decompress(base64.b64decode('{encoded}'))).items():\n"
            " m=types.ModuleType(n); m.__file__='<embedded>/'+n+'.py';sys.modules[n]=m;exec(compile(s,m.__file__,'exec'),m.__dict__)\n"
            f"sys.modules['receiver'].main({mode!r},{header!r})\n")


def upload(argv,root,raw):
    with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            line=p.stdout.readline()
            if line!=b'SEND_VERIFIED_PAYLOAD\n':
                if line:sys.stderr.buffer.write(line)
                raise ValueError('no upload or dispatch: see the remote refusal above')
            print('Admission passed at staging time; transferring verified files (training not yet started).',file=sys.stderr,flush=True)
            send(p.stdin,root,raw);p.stdin.close();shutil.copyfileobj(p.stdout,sys.stdout.buffer)
            need(p.wait()==0,'dispatch refused after transfer; use status for evidence')
        finally:
            if not p.stdin.closed:p.stdin.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('launch','status','continue','fetch'));ap.add_argument('destination',nargs='?',type=Path);a=ap.parse_args()
    need(a.destination is None or a.action=='fetch','a destination applies only to fetch')
    header={};raw=None;root=ART/'payload'
    if a.action=='launch':
        raw=(ART/'manifest.json').read_bytes(); manifest=json.loads(raw);entries=manifest['entries']
        for p in (HERE.parent/'xattn_o_v1/preflight.py',*(HERE/f for f in ('wire.py','allocation.py','dispatch.py','operator_cli.py','receiver.py'))):
            need(hashlib.sha256(p.read_bytes()).hexdigest()==entries[str(p.relative_to(HERE.parents[2]))]['sha256'],'operator code differs from sealed package: '+p.name)
        # ext4 rounds every file to blocks, and directories/inodes also need working space.
        disk=sum(((r.get('bytes',0)+4095)//4096+1)*4096 for r in entries.values())
        for name, r in entries.items():
            p=root/name
            if 'link' not in r:need(p.is_file() and not p.is_symlink() and p.stat().st_size==r['bytes'],'missing/changed local payload member: '+name)
        header=dict(sha256=hashlib.sha256(raw).hexdigest(),manifest_size=len(raw),disk_bytes=disk,fold_budget=manifest['fold_budget'])
    cmd=SSH+[shlex.join(['/usr/bin/python3','-IB','-c',bootstrap(a.action,header)])]
    if a.action=='launch':upload(cmd,root,raw)
    elif a.action=='fetch':
        path=a.destination or (ART/'results.tar.gz')
        need(not path.exists(),'destination already exists; choose a new filename')
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.partial-') as out:
            subprocess.run(cmd,check=True,stdout=out);os.link(out.name,path)
        print(path)
    else:subprocess.run(cmd,check=True)


if __name__=='__main__':
    try:main()
    except subprocess.CalledProcessError as e:sys.exit(f'Operator request exited {e.returncode}; see the refusal above.')
    except (OSError,ValueError) as e:sys.exit(str(e))
