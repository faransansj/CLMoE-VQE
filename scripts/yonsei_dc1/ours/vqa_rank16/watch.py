"""Wait at most 72h for an existing documented SSH master; never initiate a login."""
import ctypes
import datetime
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import time


def main():
    src=Path(__file__).resolve().parent; repo=src.parents[3]; e=repo/'artifacts/yonsei-dc1/vqa-rank16-20261201'
    if (e/'migrated-to-sclab3.json').exists():
        raise SystemExit('Admission retired: this run moved to SCLAB3. No socket watch installed.')
    sshdir=Path.home()/'.ssh'; masters={f'cm-faransansj@{ip}:22':host for ip,host in [('165.132.142.82','Yonsei-DC1'),('165.132.142.207','Yonsei-DC2')]}
    end=time.monotonic()+72*3600
    until=(datetime.datetime.now().astimezone()+datetime.timedelta(hours=72)).isoformat()
    def event(state, **extra):
        with (e/'admission-events.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),state=state,**extra))+'\n')
    def check(name):
        if not (sshdir/name).is_socket(): return False
        host=masters[name]
        # -O only queries the local control socket; false ProxyCommand prevents fallback on a race.
        args=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ProxyCommand=false','-S',str(sshdir/name),'-O','check',host]
        try: ok=subprocess.run(args,capture_output=True,timeout=12).returncode==0
        except subprocess.TimeoutExpired: ok=False
        if not ok: return False
        event('master_verified',host=host)
        result=subprocess.run(['bash',str(src/'admit.sh'),host,'--mux']); event('admission_command_exited',code=result.returncode,host=host)
        if result.returncode: raise SystemExit(result.returncode)
        return True
    if (e/'admission-claimed').exists(): event('already_claimed'); return
    libc=ctypes.CDLL(None,use_errno=True); fd=libc.inotify_init1(os.O_CLOEXEC); assert fd>=0
    try:
        # Install before the first check so a newly created master cannot be missed.
        if libc.inotify_add_watch(fd,os.fsencode(sshdir),0x00000100|0x00000080)<0:
            raise OSError(ctypes.get_errno(),'inotify_add_watch')
        event('waiting_for_authenticated_master',expires=until,masters=list(masters.values()))
        if any(check(n) for n in masters): return
        while time.monotonic()<end:
            readable,_,_=select.select([fd],[],[],max(0,end-time.monotonic()))
            if not readable: break
            events=os.read(fd,65536); i=0
            while i<len(events):
                _,mask,_,length=struct.unpack_from('iIII',events,i); i+=16
                name=os.fsdecode(events[i:i+length].split(b'\0',1)[0]); i+=length
                if mask & 0x00004000 and any(check(n) for n in masters): return
                if name in masters and check(name): return
        event('expired_without_master')
    finally:
        os.close(fd)


if __name__=='__main__': main()
