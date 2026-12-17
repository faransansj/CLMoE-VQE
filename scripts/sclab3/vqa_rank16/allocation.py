"""Ordinary-user GPU inspection; only read the administrator's short-lived campaign allocation."""
import math
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess
import time
import xml.etree.ElementTree as ET

from preflight import _process_reasons

CAMPAIGN = 'ours-vqa-rank16-66666-v1'
RECEIPT = Path('/run') / (CAMPAIGN + '-allocation')
BOOT = Path('/proc/sys/kernel/random/boot_id')
UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


def proc_identity(pid):
    proc = Path('/proc') / str(pid)
    info = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    return proc.stat().st_uid, int(info[19]), info[0]


def allocation():
    # Fixed path under root-owned /run, no file from an older campaign is consulted.
    try:
        fd = os.open(RECEIPT, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd) as stream:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022 or st.st_size > 1024:
            raise ValueError('Untrusted administrator allocation at ' + str(RECEIPT))
        fields = stream.read(1025).split()
    campaign, user, boot, uuid, minor, issued, pid, uid, ticks = fields
    if campaign != CAMPAIGN or user != 'user' or not UUID.fullmatch(uuid) or minor not in '12345' or len(minor) != 1:
        raise ValueError('Wrong campaign, user or device in administrator allocation')
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - float(issued)
    if boot != BOOT.read_text().strip() or not math.isfinite(age) or not 0 <= age <= 900:
        return None
    return dict(uuid=uuid, minor=int(minor), pid=int(pid), uid=int(uid), ticks=int(ticks))


def display_matches(receipt, minor, uuid, pid):
    if not receipt or (minor, uuid, pid) != (receipt['minor'], receipt['uuid'], receipt['pid']):
        return False
    try:
        uid, ticks, state = proc_identity(pid)
        return (state not in ('Z', 'X') and uid == receipt['uid'] == pwd.getpwnam('gdm').pw_uid
                and ticks == receipt['ticks'])
    except (OSError, KeyError, ValueError, IndexError):
        return False


def inspect():
    receipt = allocation()
    xml = ET.fromstring(subprocess.check_output(['/usr/bin/nvidia-smi', '-q', '-x'],
                                                env={'PATH':'/usr/bin:/bin', 'LC_ALL':'C'}, timeout=25))
    idle, rejected, candidates = [], [], []
    minors, uuids = set(), set()
    for gpu in xml.findall('gpu'):
        if gpu.findtext('product_name') not in ('NVIDIA L40S', 'L40S'):
            continue
        number = gpu.findtext('minor_number', '')
        if number not in ('1', '2', '3', '4', '5'):
            continue
        minor, uuid = int(number), gpu.findtext('uuid', '')
        if not UUID.fullmatch(uuid) or uuid in uuids or minor in minors:
            raise ValueError('Invalid or duplicate L40S device mapping')
        uuids.add(uuid); minors.add(minor)
        path = Path('/dev/nvidia' + number)
        device, ctl = path.lstat(), Path('/dev/nvidiactl').lstat()
        if not (stat.S_ISCHR(device.st_mode) and stat.S_ISCHR(ctl.st_mode) and os.access(path, os.R_OK | os.W_OK)
                and os.major(device.st_rdev) == os.major(ctl.st_rdev) and os.minor(device.st_rdev) == minor):
            raise ValueError('Invalid or inaccessible device: ' + str(path))
        items = gpu.find('processes')
        accept = None
        if items is not None and len(items) == 1 and receipt:
            accept = lambda u, p: display_matches(receipt, minor, u, p)
        reasons, details = _process_reasons(items, receipt=accept, uuid=uuid)
        mem = re.fullmatch(r'(\d+) MiB', gpu.findtext('fb_memory_usage/used', ''))
        util = gpu.findtext('utilization/gpu_util')
        if not mem or int(mem[1]) > 64:
            reasons.add('memory_unknown_or_above_64_MiB')
        if util != '0 %':
            reasons.add('utilization_unknown_or_nonzero')
        device = dict(minor=minor, uuid=uuid, used_mib=int(mem[1]) if mem else None, utilization=util)
        if receipt and (receipt['uuid'], receipt['minor']) != (uuid, minor):
            reasons.add('not_administrator_assigned_device')
        if not reasons:
            idle.append(dict(device, admission='administrator_assigned' if receipt else 'direct_verified_idle'))
        else:
            rejected.append(dict(device, reasons=sorted(reasons), graphics_details={k:sorted(v) for k,v in details.items()}))
            if (reasons == {'graphics_unverified'} and details == {'proc_exe_permission_denied': {'gdm'}}
                    and items is not None and len(items) == 1):
                candidates.append(dict(minor=minor, uuid=uuid, graphics_pids=[int(items[0].findtext('pid'))]))
    return dict(idle=sorted(idle,key=lambda d:d['minor']), allocation_needed_for=candidates, rejected=rejected)
