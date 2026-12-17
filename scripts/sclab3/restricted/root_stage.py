"""Sent by the local administrator as -c text to the OS Python; never imported from /data."""
import hashlib
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile

archive, expected = sys.argv[1:]
if os.geteuid() != 0 or os.environ.get('SUDO_USER') != 'user' or os.uname().nodename != 'user-G5500-V7':
    sys.exit('Refusing privileged installation outside SCLAB3 admin handoff')
limit = 4 << 20
with os.fdopen(os.open(archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
        sys.exit('Unexpected installer file type/size')
    payload = f.read(limit + 1)
if hashlib.sha256(payload).hexdigest() != expected:
    sys.exit('Privileged handoff checksum mismatch; no installation performed')
# Only specifically named regular files go into root's private staging area. Do not
# follow archive links, extract a tree as root, or execute files by their /data path.
with tempfile.TemporaryDirectory(prefix='scot-activate-', dir='/run') as d, tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as tar:
    for name in ('activate.sh', 'control.py', 'check-isolation.py', 'login-gate.sh'):
        member = tar.getmember('restricted/' + name)
        if not member.isfile() or member.size > 128 * 1024:
            sys.exit('Invalid control plane member: ' + name)
        with tar.extractfile(member) as src, (Path(d) / name).open('xb') as dst:
            dst.write(src.read())
    subprocess.run(['/bin/bash', str(Path(d) / 'activate.sh')], cwd='/', check=True)
