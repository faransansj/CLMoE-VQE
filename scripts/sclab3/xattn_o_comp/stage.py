"""Stage the immutable SCLAB3 G0–G4 payload, resuming a marked transfer. Never launch."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import zlib

from operator_cli import ART, HERE, SSH
from stage_receiver import PIN
from wire import BLOCK, need


def bootstrap(root,manifest,size):
    names=('preflight','allocation','wire','dispatch','receiver')
    sources={}
    for name in names:
        rel=('scripts/sclab3/xattn_o_v1/' if name=='preflight' else 'scripts/sclab3/xattn_o_comp/')+name+'.py'
        source=(root/rel).read_bytes();need(hashlib.sha256(source).hexdigest()==manifest['entries'][rel]['sha256'],'original bootstrap changed: '+name)
        sources[name]=source.decode()
    sources['stage_receiver']=(HERE/'stage_receiver.py').read_text()
    payload=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode()
    return ("import base64,json,sys,types,zlib\n"
            f"for n,s in json.loads(zlib.decompress(base64.b64decode('{payload}'))).items():\n"
            " m=types.ModuleType(n);m.__file__='<embedded>/'+n+'.py';sys.modules[n]=m;exec(compile(s,m.__file__,'exec'),m.__dict__)\n"
            f"try:sys.modules['stage_receiver'].main({size})\n"
            "except (OSError,ValueError,RuntimeError) as e:sys.exit(str(e))\n")


def stage(argv,root,raw,entries):
    with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            need(p.stdout.readline()==b'SEND_MANIFEST\n','staging refused before transfer; see the reason above')
            p.stdin.write(raw);p.stdin.flush();line=p.stdout.readline()
            need(line,'manifest not accepted; see the reason above')
            reply=json.loads(line);bits=base64.b64decode(reply['send_bits'],validate=True)
            need(len(bits)==(len(entries)+7)//8,'invalid transfer request')
            print(f"{reply['verified_existing']} members already verified. Transferring remaining members; no training is running from this command.",file=sys.stderr,flush=True)
            for i,(name,r) in enumerate(entries.items()):
                if bits[i//8]&(1<<(i%8)):
                    path=root/name;need('link' not in r and path.is_file() and not path.is_symlink() and path.stat().st_size==r['bytes'],'unexpected local member: '+name)
                    with path.open('rb') as stream:shutil.copyfileobj(stream,p.stdin,BLOCK)
            p.stdin.close();shutil.copyfileobj(p.stdout,sys.stdout.buffer);need(p.wait()==0,'not confirmed sealed: use status; repeat stage only for your marked incomplete transfer')
        finally:
            if not p.stdin.closed:p.stdin.close()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    raw=(ART/'manifest.json').read_bytes();need(hashlib.sha256(raw).hexdigest()==PIN,'expected original frozen 18cf… package; nothing sent')
    m=json.loads(raw);root=ART/'payload';code=bootstrap(root,m,len(raw))
    stage(SSH+[shlex.join(['/usr/bin/python3','-IB','-c',code])],root,raw,m['entries'])


if __name__=='__main__':
    try:main()
    except (OSError,ValueError) as e:sys.exit(str(e))
