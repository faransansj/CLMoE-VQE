"""Length-delimited private transfer: verify bytes before use; never unpack archive paths."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat

BLOCK = 1 << 20


def need(ok, msg):
    if not ok: raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(BLOCK), b''): h.update(chunk)
    return h.hexdigest()


def inventory(root, tops):
    entries = {}
    for top in sorted(tops):
        for parent, dirs, files in os.walk(root/top, followlinks=False):
            dirs[:] = [d for d in dirs if d!='__pycache__']
            for leaf in sorted(dirs + files):
                p = Path(parent)/leaf; s = p.lstat(); name = str(p.relative_to(root))
                if stat.S_ISDIR(s.st_mode): continue
                if stat.S_ISLNK(s.st_mode):
                    target = os.readlink(p)
                    need(not Path(target).is_absolute() and p.resolve(strict=True).is_relative_to(root.resolve()), 'external link: '+name)
                    entries[name] = {'link':target}
                else:
                    need(stat.S_ISREG(s.st_mode), 'special file: '+name)
                    entries[name] = dict(bytes=s.st_size, sha256=sha(p), executable=bool(s.st_mode&0o111), mtime_ns=s.st_mtime_ns)
    return entries


def meta(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':')).encode()


def send(stream, root, raw):
    stream.write(raw)
    for name,r in json.loads(raw)['entries'].items():
        if 'link' not in r:
            with (root/name).open('rb') as f: shutil.copyfileobj(f,stream,BLOCK)
    stream.flush()


def receive(stream, dest, size, seal):
    need(0<size<=64*(1<<20), 'manifest size out of bounds')
    raw = stream.read(size); need(len(raw)==size and hashlib.sha256(raw).hexdigest()==seal, 'bad manifest digest')
    entries=json.loads(raw)['entries']; links={}
    for name,r in entries.items():
        path=PurePosixPath(name)
        need(not path.is_absolute() and '..' not in path.parts and str(path)==name and path.parts, 'unsafe member')
        p=dest/path; p.parent.mkdir(parents=True,exist_ok=True)
        if 'link' in r:
            need(not Path(r['link']).is_absolute(), 'absolute link'); links[p]=r['link']; continue
        left=r['bytes']; need(type(left) is int and left>=0,'invalid member length'); h=hashlib.sha256()
        with p.open('xb') as f:
            while left:
                chunk=stream.read(min(left,BLOCK)); need(chunk,'transfer truncated: '+name)
                f.write(chunk); h.update(chunk); left-=len(chunk)
            if r['executable']: os.fchmod(f.fileno(),0o700)
        need(h.hexdigest()==r['sha256'],'corrupt member: '+name)
        os.utime(p,ns=(r['mtime_ns'],r['mtime_ns']))
    for p,t in links.items(): p.symlink_to(t)
    need(all(p.resolve(strict=True).is_relative_to(dest.resolve()) for p in links),'escaping or broken link')
    return raw
