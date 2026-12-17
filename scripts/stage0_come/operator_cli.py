"""Workstation-only operator for one fresh Stage 0-A run. Launch prompts for a currently allocated L40S UUID."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from operator_remote import RECEIPTS, UUID, campaign

COMP = REPO/'scripts/sclab3/xattn_o_comp'
SSH = ['ssh','-F','/dev/null','-T','-x','-a','-o','StrictHostKeyChecking=yes','-o','ClearAllForwardings=yes',
       '-o','ControlPath=none','-o','IdentitiesOnly=yes','-o','PreferredAuthentications=keyboard-interactive,password',
       '-o','ConnectTimeout=15','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=4','user@165.132.172.62']


def allocation_source(adaptive=False):
    source = (COMP/'allocation.py').read_text()
    old = "CAMPAIGN = 'ours-xattn-o-comp-6666-v1'"
    if source.count(old) != 1: raise ValueError('unexpected allocation helper version')
    return source.replace(old, f'CAMPAIGN = {campaign(adaptive)!r}')


def sources(adaptive=False):
    files = [p for d in ('ours_core','ours_vlt5/src','scripts/stage0_come') for p in (REPO/d).rglob('*.py')]
    files.extend(REPO/p for p in RECEIPTS)
    if adaptive: files.append(REPO/'docs/adaptive-come-lora-research-plan.md')
    files.append(REPO/'artifacts/yonsei-dc1/come-router-gate-3075311/verdict.json')
    for p in (HERE/'train_arm.py', HERE/'scoring.py'):
        if p not in files: raise ValueError(f'missing required entry point: {p}')
    if any(p.is_symlink() or not p.resolve().is_relative_to(REPO) for p in files): raise ValueError('unexpected external code or evidence')
    result = {str(p.relative_to(REPO)):p.read_text() for p in files}
    result['scripts/stage0_come/allocation.py'] = allocation_source(adaptive)
    result['scripts/stage0_come/preflight.py'] = (COMP.parent/'xattn_o_v1/preflight.py').read_text()
    return result


def remote_command(action, uuid, digest, adaptive=False):
    # Execute the read-only admission code sent by this checkout, not unverified server code.
    modules = {'allocation':allocation_source(adaptive), 'preflight':(COMP.parent/'xattn_o_v1/preflight.py').read_text(),
               'operator_remote':(HERE/'operator_remote.py').read_text()}
    block = ('import sys,types\n'+f'for n,s in {modules!r}.items():\n'
             " m=types.ModuleType(n);sys.modules[n]=m;m.__file__='<operator>/'+n+'.py';exec(compile(s,m.__file__,'exec'),m.__dict__)\n"
             +f"sys.modules['operator_remote'].remote({action!r},{uuid!r},{digest!r},{adaptive!r})")
    return [*SSH, shlex.join(['/usr/bin/python3','-IB','-c',block])]


def fetch(cmd, dest):
    if os.path.lexists(dest): raise ValueError(f'will not replace {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Only a successful SSH transfer and complete gzip stream may publish a result. Never extract server paths.
    with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
        subprocess.run(cmd, stdout=f, check=True); f.flush(); f.seek(0)
        with gzip.GzipFile(fileobj=f) as gz, open(os.devnull,'wb') as sink: shutil.copyfileobj(gz,sink,1<<20)
        os.link(f.name,dest)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adaptive',action='store_true',help='select the separate eight-arm Adaptive CoME-LoRA campaign')
    sub = parser.add_subparsers(dest='action',required=True)
    start = sub.add_parser('launch'); start.add_argument('--allocated-uuid',help='explicitly allocated for this campaign, never inferred from idle telemetry')
    sub.add_parser('status'); sub.add_parser('allocation-source',help='print standalone script for administrator review, not execution on this workstation')
    download = sub.add_parser('fetch'); download.add_argument('destination',type=Path,nargs='?')
    sub.add_parser('continue', help='resume only before an unattempted arm after allocation/resource admission blocked')
    a = parser.parse_args()
    if a.action == 'allocation-source': print(allocation_source(a.adaptive),end=''); return
    if a.action == 'launch':
        uuid = a.allocated_uuid or input(f'L40S UUID explicitly allocated for {campaign(a.adaptive)} (not an index or old receipt): ').strip()
        if not UUID.fullmatch(uuid): parser.error('expected currently authorized GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx')
        blob = json.dumps(sources(a.adaptive), sort_keys=True, separators=(',',':')).encode()
        if len(blob)>=32<<20: raise ValueError('stage upload too large')
        subprocess.run(remote_command('launch',uuid,hashlib.sha256(blob).hexdigest(),a.adaptive),input=blob,check=True)
    elif a.action=='fetch':
        folder = 'come-stage0-adaptive' if a.adaptive else 'come-stage0-a'
        fetch(remote_command('fetch','','',a.adaptive),a.destination or REPO/'artifacts/sclab3'/folder/'results.tar.gz')
    else: subprocess.run(remote_command(a.action,'','',a.adaptive),check=True)


if __name__ == '__main__':
    try: main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc: sys.exit(str(exc))
