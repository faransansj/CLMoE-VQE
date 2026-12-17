"""With the administrator's own terminal, attest idle approved GPUs then continue as SCLAB3 user."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zlib

from operator_cli import ART, HERE, SSH
from wire import need
import admin_flow


def command(existing=False):
    raw=(ART/'manifest.json').read_bytes();need(hashlib.sha256(raw).hexdigest()==admin_flow.PIN,'unexpected frozen manifest');entries=json.loads(raw)['entries'];sources={}
    for name in ('preflight','allocation','wire','dispatch','receiver'):
        rel=('scripts/sclab3/xattn_o_v1/' if name=='preflight' else 'scripts/sclab3/xattn_o_comp/')+name+'.py'
        data=(ART/'payload'/rel).read_bytes();need(hashlib.sha256(data).hexdigest()==entries[rel]['sha256'],'changed frozen helper: '+name);sources[name]=data.decode()
    sources.update({n:(HERE/(n+'.py')).read_text() for n in ('admin_scope','admin_flow')})
    packed=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode()
    code=("import sys,types,base64,zlib,json\n"
          f"sources=json.loads(zlib.decompress(base64.b64decode('{packed}')))\n"
          "for n,s in sources.items():\n m=types.ModuleType(n);m.__file__='<embedded>/'+n+'.py';sys.modules[n]=m;exec(compile(s,m.__file__,'exec'),m.__dict__)\n"
          f"try:sys.modules['admin_flow'].run(sources['admin_scope'],{bool(existing)!r})\n"
          "except (ValueError,RuntimeError,OSError) as e:sys.exit(str(e))\n")
    ssh=['-tt' if v=='-T' else v for v in SSH]
    return ssh+[shlex.join(['/usr/bin/python3','-ISB','-c',code])]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--show-verifier',action='store_true',help='display the pinned verifier locally; no SSH')
    mode.add_argument('--existing-receipt',action='store_true',help='consume an already issued manual administrator receipt, without sudo')
    args=ap.parse_args()
    verifier=ART/'payload/scripts/sclab3/xattn_o_comp/allocation.py';content=admin_flow.checked_bytes(verifier)
    if args.show_verifier:sys.stdout.buffer.write(content);return 0
    need(sys.stdin.isatty() and sys.stdout.isatty(),'Run from your own interactive terminal; no piped credentials.')
    print('Using sealed SCLAB3 Ours G0–G4 only. Root may verify allocation.py '+admin_flow.ALLOC+' (inspect offline with --show-verifier); all jobs run as user.',flush=True)
    return subprocess.call(command(args.existing_receipt))  # Credentials belong only to SSH/sudo on the user's terminal.


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError) as exc:sys.exit(str(exc))
