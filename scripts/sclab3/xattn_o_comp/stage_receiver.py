"""Stage-only v2 transport; never dispatch, remove, replace or adopt an existing legacy tree."""
import base64
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time

from dispatch import BASE, FOLDS, HEADROOM, device_report, enter, owner_host, room, slots
from preflight import check
from wire import BLOCK, need, sha

PIN='18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
MARK='stage-v2.json'
DIRS={'control','payload','logs','runs','cache','tmp'}
UUID=re.compile(r'GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}', re.ASCII)


def coverable(report):
    """Candidate for *storage only*, never a GPU permission or an idle decision."""
    def covered(row):
        details=row.get('graphics_details',{}); owners=details.get('proc_exe_permission_denied',[])
        return (row.get('name') in ('NVIDIA L40S','L40S') and UUID.fullmatch(row.get('uuid',''))
                and row.get('reasons')==['graphics_unverified'] and set(details)=={'proc_exe_permission_denied'}
                and owners and set(owners)<={'gdm','Debian-gdm','sddm','lightdm','other_user','root'}
                and type(row.get('used_mib')) is int and 0<=row['used_mib']<=64 and row.get('util_pct')==0)
    return [row['uuid'] for row in report.get('rejected_gpus',[]) if covered(row)]


def unavailable(report):
    return 'No directly eligible or strictly receipt-coverable idle L40S. No admission. '+json.dumps(report.get('rejected_gpus',[]),separators=(',',':'))


def write_new(path,mode,fill):
    # Linux ext4: anonymous bytes disappear even on SIGKILL. One link makes a complete
    # member visible, never replaces an existing file. No persistent partial to clean.
    parent=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fd=os.open('.',os.O_TMPFILE|os.O_RDWR,mode,dir_fd=parent)
        with os.fdopen(fd,'wb') as out:
            fill(out);out.flush()
            os.link('/proc/self/fd/'+str(fd),path.name,dst_dir_fd=parent,follow_symlinks=True)
    finally:os.close(parent)


def regular(path,dev):
    s=path.lstat();need(s.st_dev==dev and s.st_uid==os.getuid() and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and not s.st_mode&0o077,'unexpected file identity: '+str(path));return s


def directory(path,dev):
    s=path.lstat();need(s.st_dev==dev and s.st_uid==os.getuid() and stat.S_ISDIR(s.st_mode) and stat.S_IMODE(s.st_mode)==0o700,'unexpected directory: '+str(path))


def stable(base,st):
    need(os.path.samestat(base.lstat(),st) and os.path.samestat(Path('.').stat(),st),'workspace identity changed; stopped without cleanup')


@contextmanager
def workspace(base,pin,created):
    enter(base); fd=os.open('.',os.O_RDONLY|os.O_DIRECTORY);st=os.fstat(fd)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another staging transfer is active; do not interrupt it.') from None
        stable(base,st);marker=Path(MARK)
        binding={'format':'ours-comp-resumable-stage-v2','manifest':pin,'device':st.st_dev,'inode':st.st_ino,'uid':st.st_uid}
        if created:
            need(not any(Path('.').iterdir()),'new workspace is not empty')
            write_new(marker,0o600,lambda f:f.write(json.dumps(binding).encode()))
        need(marker.exists(),'Legacy/unmarked staging or launch: use original status; do not adopt, remove or retry it.')
        ms=regular(marker,st.st_dev);need(ms.st_size<1024 and json.loads(marker.read_bytes())==binding,'foreign/changed staging workspace')
        need(not os.path.lexists('control/sealed.json') and not os.path.lexists('control/queue.json'),'Already sealed or dispatched: use original status/continue, not another upload.')
        need({p.name for p in Path('.').iterdir()}<=(DIRS|{MARK}),'foreign workspace entries; no changes made')
        for name in DIRS:
            p=Path(name)
            if os.path.lexists(p):
                directory(p,st.st_dev)
                if name not in ('control','payload'):need(not any(p.iterdir()),'existing run/log/cache/temp entries; no changes made')
        ctl=Path('control'); allowed={'manifest.json',*('reserve-'+g for g in FOLDS)}
        if ctl.exists():need({p.name for p in ctl.iterdir()}<=allowed,'foreign control entry or active queue; cannot resume')
        for name in DIRS:Path(name).mkdir(mode=0o700,exist_ok=True)
        yield st
    finally:os.close(fd)


def inspected(entries,dev):
    """Account for every on-disk object before allowing continuation. No link traversal."""
    dest=Path('payload'); dirs={str(parent) for k in entries for parent in Path(k).parents};found=set()
    def fail(err):raise err
    for root,ds,fs in os.walk(dest,followlinks=False,onerror=fail):
        for n in ds+fs:
            p=Path(root)/n;key=p.relative_to(dest).as_posix();s=p.lstat()
            if stat.S_ISDIR(s.st_mode):
                need(key in dirs,'foreign directory: '+key);directory(p,dev);continue
            need(key in entries,'foreign entry: '+key);r=entries[key]
            if 'link' in r:
                need(stat.S_ISLNK(s.st_mode) and s.st_uid==os.getuid() and s.st_dev==dev and os.readlink(p)==r['link'],'unexpected link: '+key)
            else:
                s=regular(p,dev);need(stat.S_IMODE(s.st_mode)==(0o700 if r['executable'] else 0o600) and s.st_size==r['bytes'] and s.st_mtime_ns==r['mtime_ns'] and sha(p)==r['sha256'],'existing member mismatch: '+key)
            found.add(key)
    return found


def copy_member(reader,p,r):
    def fill(out):
        left=r['bytes'];h=hashlib.sha256()
        while left:
            chunk=reader.read(min(left,BLOCK));need(chunk,'Upload interrupted. Resume using the same stage.py command.')
            out.write(chunk);left-=len(chunk);h.update(chunk)
        need(h.hexdigest()==r['sha256'],'transfer hash mismatch: '+str(p));out.flush();os.utime(out.fileno(),ns=(r['mtime_ns'],r['mtime_ns']))
    write_new(p,0o700 if r['executable'] else 0o600,fill)


def transfer(base,st,reader,raw,seal):
    m=json.loads(raw);entries=m['entries'];budget=m['fold_budget'];ctl=Path('control');mp=ctl/'manifest.json'
    if mp.exists():
        s=regular(mp,st.st_dev);need(s.st_size==len(raw) and sha(mp)==seal,'existing manifest differs')
    found=inspected(entries,st.st_dev); keys=list(entries); bits=bytearray((len(keys)+7)//8);remaining=0
    for i,k in enumerate(keys):
        if k not in found:
            remaining+=(((entries[k].get('bytes',0)+4095)//4096)+1)*4096
            if 'link' not in entries[k]:bits[i//8]|=1<<(i%8)
    reserves=[]
    for fold in FOLDS:
        p=ctl/('reserve-'+fold)
        if os.path.lexists(p):
            s=regular(p,st.st_dev);need(s.st_size==budget and s.st_blocks*512>=budget,'invalid existing reservation')
        else:reserves.append(p)
    floor=HEADROOM+remaining+len(reserves)*budget+(0 if mp.exists() else len(raw))+8192
    need(shutil.disk_usage('.').free>=floor,f'Need {floor} free bytes to complete this stage; existing files untouched.')
    if not mp.exists():write_new(mp,0o600,lambda f:f.write(raw))
    print(json.dumps({'send_bits':base64.b64encode(bits).decode(),'verified_existing':len(found)}),flush=True)
    for i,k in enumerate(keys):
        if bits[i//8]&(1<<(i%8)):
            p=Path('payload')/k;p.parent.mkdir(mode=0o700,parents=True,exist_ok=True);copy_member(reader,p,entries[k])
    need(not reader.read(1),'unexpected trailing upload data')
    for k,r in entries.items():
        if 'link' in r and k not in found:
            p=Path('payload')/k;p.parent.mkdir(mode=0o700,parents=True,exist_ok=True);p.symlink_to(r['link'])
    dest=(base/'payload');need(all((dest/k).resolve(strict=True).is_relative_to(dest) for k,r in entries.items() if 'link' in r),'unresolved internal link')
    stable(base,st)
    need(shutil.disk_usage('.').free>=HEADROOM+len(reserves)*budget,'disk space changed; retry stage only when capacity returns')
    for p in reserves:write_new(p,0o600,lambda out:os.posix_fallocate(out.fileno(),0,budget))
    meta=dict(sha256=seal,fold_budget=budget,manifest_size=len(raw),received_ns=time.time_ns(),transport='verified-resume-v2')
    stable(base,st);write_new(ctl/'sealed.json',0o600,lambda f:f.write(json.dumps(meta).encode()))


def main(size):
    os.umask(0o077);os.environ.update(PATH='/usr/bin:/bin',LC_ALL='C');owner_host()
    base=BASE
    if os.path.lexists(base):
        enter(base);need(os.path.lexists(MARK),'Existing legacy/unmarked workspace: use original status; do not adopt or delete.')
        need(not os.path.lexists('control/sealed.json') and not os.path.lexists('control/queue.json'),'Already sealed or dispatched: use original status, not stage.')
    # Always decline the receipt callback here: it supplies rejection UUIDs but
    # cannot turn a permission denial into admission, even if an old receipt exists.
    report=check(receipt=lambda *_:False);need(report['ok'] or coverable(report),unavailable(report))
    need(slots(room(),0)>0,'need 48 GiB RAM and 8 GiB headroom');need(0<size<=64*(1<<20),'invalid manifest size')
    print('SEND_MANIFEST',flush=True);reader=sys.stdin.buffer;raw=reader.read(size)
    need(len(raw)==size and hashlib.sha256(raw).hexdigest()==PIN,'not the original frozen manifest')
    try:base.mkdir(mode=0o700);created=True
    except FileExistsError:created=False
    with workspace(base,PIN,created) as st:transfer(base,st,reader,raw,PIN)
    # An actionable post-upload observation only. No job, worker, or GPU reservation here.
    result={'state':'STAGED_NOT_DISPATCHED','training_started':False,'next':'operator_cli.py continue'}
    try:
        current=device_report()
        if not current['ok']:
            uuids=coverable(current)
            if uuids:result.update(allocation_needed_for=uuids,detail='Ask the administrator to independently allocate/attest one or more listed UUIDs now, then use continue; do not upload again.')
            else:result['detail']=unavailable(current)
    except (OSError,ValueError,RuntimeError) as exc:result['detail']='Staging complete. Check before continuing: '+str(exc)
    print(json.dumps(result),flush=True)
