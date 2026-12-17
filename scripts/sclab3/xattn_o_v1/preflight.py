"""User-run read-only admission report; no install, copy, hold or training.

An L40S needs <=64 MiB used, exactly 0 % GPU utilization, and no processes
except verified allowlisted graphics contexts (<=16 MiB each). On no match,
rejected_gpus shows up to 16 devices, matching models first; omitted_gpus
counts the rest. Null telemetry is unknown, not evidence of activity.
For graphics_unverified, graphics_details maps fixed failure codes to distinct
observed process-directory owner labels ([] if no executable check was made).
Owners are a best-effort later observation, not proof of process identity.
"""
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import socket
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def require(test, reason):
    if not test: raise RuntimeError(reason)


def _process_reasons(items, *, receipt=None, uuid=None):
    details={}
    if items is None or (items.text or '').strip(): return {'process_telemetry_unknown'},details
    reasons=set()
    shell='/usr/bin/gnome-shell'
    for item in items:
        kind=item.findtext('type')
        if item.tag!='process_info':
            reasons.add('process_telemetry_unknown')
        elif kind in ('C','C+G','M+C','M+C+G'):
            reasons.add('compute_process')
        elif kind!='G':
            reasons.add('process_telemetry_unknown')
        else:
            name=item.findtext('process_name'); pid=item.findtext('pid','')
            mem=re.fullmatch(r'(\d+) MiB',item.findtext('used_memory',''))
            known_name=name not in (None,'','N/A')
            if known_name and (name!=shell or (mem and int(mem[1])>16)):
                reasons.add('graphics_not_allowlisted')
                continue
            valid_pid=re.fullmatch('[1-9][0-9]*',pid)
            if not known_name: details.setdefault('gpu_process_name_unknown',set())
            if not mem: details.setdefault('gpu_process_memory_unknown',set())
            if not valid_pid: details.setdefault('gpu_pid_invalid',set())
            if known_name and mem and valid_pid:
                error=_shell_error(pid,shell)
                if error == 'proc_exe_permission_denied' and receipt is not None and receipt(uuid, int(pid)):
                    continue
                if error:
                    details.setdefault(error,set()).add(_observed_owner(pid))
    if details: reasons.add('graphics_unverified')
    return reasons,details


def _observed_owner(pid):
    try:
        uid=os.stat('/proc/'+pid).st_uid
        if uid==os.getuid(): return 'own'
        if uid==0: return 'root'
        name=pwd.getpwuid(uid).pw_name
        return name if name in ('gdm','Debian-gdm','sddm','lightdm') else 'other_user'
    except (OSError,KeyError): return 'unknown'


def _shell_error(pid,shell):
    try:
        executable=open('/proc/'+pid+'/exe','rb')
    except PermissionError: return 'proc_exe_permission_denied'
    except (FileNotFoundError,ProcessLookupError): return 'proc_exe_unavailable'
    except OSError: return 'proc_exe_io_error'

    try:
        with executable as f:
            s=os.fstat(f.fileno())
            try: current=os.stat(shell)
            except OSError: return 'trusted_shell_unavailable'
            if os.path.samestat(s,current): return None
            if s.st_nlink!=0: return 'live_inode_mismatch'
            if (s.st_dev!=current.st_dev or s.st_uid!=0 or not stat.S_ISREG(s.st_mode)
                    or s.st_mode&0o022):
                return 'deleted_metadata_mismatch'
            if s.st_size!=27264: return 'deleted_pinned_size_mismatch'
            if os.readlink('/proc/self/fd/'+str(f.fileno()))!=shell+' (deleted)':
                return 'deleted_path_mismatch'
            if hashlib.sha256(f.read(27265)).hexdigest()!='eb386ccf4cf786e8400e0f769abd7882143a39b0bd1919b35d67756aa30a5d3d':
                return 'deleted_pinned_digest_mismatch'
            return None
    except OSError: return 'proc_exe_io_error'


def check(*, receipt=None):
    host=socket.gethostname().split('.')[0]; user=pwd.getpwuid(os.getuid()).pw_name
    require(host=='user-G5500-V7' and user=='user' and os.getuid()!=0,'Expected documented SCLAB3 host and unprivileged user')
    data=Path('/data'); parent=data/'midori'; st=parent.lstat()
    mount=subprocess.check_output(['findmnt','-rn','-o','TARGET,FSTYPE','-M',str(data)],text=True,timeout=5).split()
    require(mount==['/data','ext4'] and data.resolve()==data and parent.resolve()==parent and data.stat().st_dev!=Path('/').stat().st_dev and st.st_dev==data.stat().st_dev and stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and os.access(parent,os.W_OK|os.X_OK),'Need real separate ext4 /data and writable user-owned /data/midori')
    fs=os.statvfs(parent); free=fs.f_bavail*fs.f_frsize
    require(free>=17*(1<<30),'Need at least 17 GiB free on /data')
    devices=[]; rejected=[]; other=[]; total=0
    xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=25))
    for gpu in xml.findall('gpu'):
        total+=1
        name=gpu.findtext('product_name'); minor=gpu.findtext('minor_number','')
        valid_minor=re.fullmatch(r'[0-9]{1,3}',minor)
        mem=re.fullmatch(r'(\d+) MiB',gpu.findtext('fb_memory_usage/used',''))
        util=gpu.findtext('utilization/gpu_util','')
        pct=re.fullmatch(r'(0|[1-9][0-9]?|100) %',util)
        if name in ('NVIDIA L40S','L40S'):
            uuid=gpu.findtext('uuid','')
            require(valid_minor and re.fullmatch(r'GPU-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}',uuid),'Invalid device identity')
            node=Path('/dev/nvidia'+minor).lstat(); ctl=Path('/dev/nvidiactl').lstat()
            require(stat.S_ISCHR(ctl.st_mode) and stat.S_ISCHR(node.st_mode) and os.minor(node.st_rdev)==int(minor) and os.major(node.st_rdev)==os.major(ctl.st_rdev),'Invalid device mapping')
            used=int(mem[1]) if mem else None
            reasons,details=_process_reasons(gpu.find('processes'), receipt=receipt, uuid=uuid)
            if used is None: reasons.add('memory_unknown')
            elif used>64: reasons.add('memory_over_64_mib')
            if not pct: reasons.add('utilization_unknown')
            elif util!='0 %': reasons.add('utilization_nonzero')
            if not reasons:
                devices.append({'minor':int(minor),'uuid':uuid,'used_mib':used})
                continue
            bucket=rejected
        else:
            # Non-matching models need no identity, mapping or process inspection.
            reasons={'not_l40s' if name and name!='N/A' else 'product_name_unknown'}
            details={}
            used=int(mem[1]) if mem and len(mem[1])<=10 else None
            bucket=other
        if len(bucket)<16:
            safe_name=name if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}',name or '') else None
            bucket.append(dict(minor=int(minor) if valid_minor else None,name=safe_name,
                               used_mib=used,util_pct=int(pct[1]) if pct else None,reasons=sorted(reasons)))
            if receipt is not None and bucket is rejected:
                bucket[-1]['uuid']=uuid
            if details:
                bucket[-1]['graphics_details']={code:sorted(owners) for code,owners in sorted(details.items())}
    if not devices:
        shown=(rejected+other)[:16]
        return dict(ok=False,error='No available L40S passed the native compute/graphics/0%/64-MiB checks',
                    rejected_gpus=shown,omitted_gpus=total-len(shown))
    return dict(kind='sclab3-xattn-o-preflight-v1',ok=True,host=host,user=user,time_ns=time.time_ns(),data_parent=str(parent),parent_dev=st.st_dev,parent_ino=st.st_ino,free_bytes=free,idle_l40s=devices,driver=xml.findtext('driver_version'),no_training_or_hold=True)


if __name__=='__main__':
    try:
        report=check()
        print(json.dumps(report,separators=(',',':')))
        if not report['ok']: sys.exit(1)
    except Exception as ex: print(json.dumps({'ok':False,'error':str(ex)})); sys.exit(1)
