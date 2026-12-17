"""Ordinary-user restriction on the frozen device report (including every pre-spawn rescan)."""
import hashlib
import json
import os
import stat
import time

from allocation import BOOT, CAMPAIGN, RECEIPT, TTL
from wire import need

APPROVED=(
    'GPU-7576b72d-45ba-6626-5ca6-98d6a1601aef',
    'GPU-390c7168-55ac-a06e-e6c4-de73ff48f5bc',
    'GPU-001d9561-a1f8-99cb-3d38-f0e4cb0f881b',
    'GPU-5c6241e6-eb1d-8527-adff-9e1d72b33ab8',
    'GPU-e8f48b34-585f-ac6a-7e14-5cb99caed4cc',
)


def grant():
    fd=os.open(RECEIPT,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and not st.st_uid and not st.st_mode&0o022 and st.st_size<=16384,'untrusted allocation receipt')
        buf=f.read(16385);need(len(buf)<=16384,'oversized allocation receipt')
    r=json.loads(buf); now=time.monotonic()
    need(r['campaign']==CAMPAIGN and r['user']=='user' and r['boot']==BOOT.read_text().strip()
         and r['issued']<=now<=r['expires']<=r['issued']+TTL and isinstance(r['devices'],dict)
         and bool(r['devices']) and set(r['devices'])<=set(APPROVED),'receipt expired, changed or outside approved UUIDs')
    return tuple(u for u in APPROVED if u in r['devices']),hashlib.sha256(buf).hexdigest()


def restricted(original,allowed,digest):
    def scan():
        report=original()  # retain executable checks, sensor validity, storage, utilization, and device mapping
        try:valid=grant()==(allowed,digest)
        except (OSError,ValueError,KeyError,TypeError):valid=False
        devices=[g for g in report.get('idle_l40s',[]) if valid and g['uuid'] in allowed]
        out={**report,'ok':bool(devices),'idle_l40s':devices}
        if not valid:out['error']='Allocation receipt expired or changed; run admin_start.py to attest remaining folds.'
        elif not devices:out['error']='No currently admitted UUID in this allocation.'
        return out
    return scan
