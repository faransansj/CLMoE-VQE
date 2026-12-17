"""Optional one-campaign receipt. Issuance is for a host administrator, never the login user.

An administrator independently chooses idle UUIDs after coordinating allocation, reviews
this standalone file, and runs a trusted root-owned copy with isolated system Python.
No package imports, SSH, service, sudo rule, or changes to other users' processes.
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
import tempfile
import time
import xml.etree.ElementTree as ET

CAMPAIGN = 'ours-xattn-o-comp-6666-v1'
RECEIPT = Path('/run/' + CAMPAIGN + '-allocation.json')
BOOT = Path('/proc/sys/kernel/random/boot_id')
TTL = 3600
DIGEST = 'eb386ccf4cf786e8400e0f769abd7882143a39b0bd1919b35d67756aa30a5d3d'


def identity(pid):
    proc = Path('/proc') / str(pid)
    # Kernel field 22; comm (field 2) may contain spaces and parentheses.
    ticks = int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    return [pid, proc.stat().st_uid, ticks]


def accepted(uuid, pid):
    try:
        fd = os.open(RECEIPT, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd) as stream:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid or st.st_mode & 0o022 or st.st_size > 16384:
                return False
            r = json.load(stream)
        now = time.monotonic()
        current = identity(pid)
        return (r['campaign'] == CAMPAIGN and r['user'] == 'user' and r['boot'] == BOOT.read_text().strip()
                and 0 <= now-r['issued'] <= TTL and now <= r['expires'] <= r['issued'] + TTL
                and current[1] != os.getuid() and current in r['devices'][uuid])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def inspect_display(item):
    pid = int(item.findtext('pid', ''))
    shell = '/usr/bin/gnome-shell'
    if (item.tag != 'process_info' or item.findtext('type') != 'G' or item.findtext('process_name') != shell
            or not re.fullmatch(r'(?:[0-9]|1[0-6]) MiB', item.findtext('used_memory', ''))):
        raise ValueError('non-display, unknown or oversized context')
    before = identity(pid)
    with open(f'/proc/{pid}/exe', 'rb') as f:
        s = os.fstat(f.fileno()); installed = os.stat(shell)
        if not stat.S_ISREG(s.st_mode) or s.st_uid or s.st_mode & 0o022:
            raise ValueError('untrusted display executable')
        if not os.path.samestat(s, installed) and not (
            s.st_dev == installed.st_dev and s.st_nlink == 0 and s.st_size == 27264
            and os.readlink('/proc/self/fd/' + str(f.fileno())) == shell+' (deleted)'
            and hashlib.sha256(f.read(27265)).hexdigest() == DIGEST
        ):
            raise ValueError('unrecognized display executable')
    if before != identity(pid):
        raise ValueError('process identity changed')
    return before


def issue(uuids):
    here = Path(__file__).absolute()
    if (os.geteuid() != 0 or not sys.flags.isolated or socket.gethostname().split('.')[0] != 'user-G5500-V7'
            or not uuids or len(set(uuids)) != len(uuids) or len(uuids)>6):
        raise ValueError('requires isolated administrator interpreter, SCLAB3, and explicitly allocated UUID(s)')
    for path in (here, *here.parents):
        s = path.lstat()
        if s.st_uid or s.st_mode & 0o022 or stat.S_ISLNK(s.st_mode):
            raise ValueError('use a reviewed copy in an administrator-owned non-writable directory')
    env = {'PATH':'/usr/bin:/bin', 'LC_ALL':'C'}
    xml = ET.fromstring(subprocess.check_output(['/usr/bin/nvidia-smi','-q','-x'], env=env, timeout=25))
    devices = {}
    for gpu in xml.findall('gpu'):
        uid = gpu.findtext('uuid'); p = gpu.find('processes')
        if uid not in uuids: continue
        mem = re.fullmatch(r'(\d+) MiB',gpu.findtext('fb_memory_usage/used',''))
        if (gpu.findtext('product_name') not in ('L40S','NVIDIA L40S') or not mem or int(mem[1])>64
                or gpu.findtext('utilization/gpu_util')!='0 %' or p is None or (p.text or '').strip()):
            raise ValueError('requested device is busy or telemetry is unknown: ' + uid)
        devices[uid] = [inspect_display(item) for item in p]
    if set(devices) != set(uuids): raise ValueError('requested UUID absent')
    now = time.monotonic()
    receipt = dict(campaign=CAMPAIGN,user='user',boot=BOOT.read_text().strip(),issued=now,expires=now+TTL,devices=devices)
    with tempfile.NamedTemporaryFile(mode='w',dir=RECEIPT.parent,prefix='.'+CAMPAIGN+'-',delete=False) as f:
        json.dump(receipt,f); f.flush(); os.fchmod(f.fileno(),0o644); os.fsync(f.fileno())
    os.replace(f.name,RECEIPT)
    print('Assigned for up to one hour:', ', '.join(uuids), 'No jobs started.')


if __name__=='__main__':
    issue(sys.argv[1:])
