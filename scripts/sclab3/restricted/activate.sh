#!/bin/bash
# Run only as the administrator via sudo from the authenticated, private staging tree.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C
umask 077
exec /usr/bin/python3 -I - "${BASH_SOURCE[0]}" <<'PY'
import fcntl, hashlib, os, pathlib, stat, sys, tempfile
P = pathlib.Path
if os.getuid() != 0 or os.environ.get('SUDO_USER') != 'user' or os.uname().nodename.split('.')[0] != 'user-G5500-V7':
    sys.exit('Expected the SCLAB3 administrator running sudo.')
source = P(os.path.abspath(sys.argv[1])).parent
if source.parent != P('/run') or not source.name.startswith('scot-activate-'):
    sys.exit('Expected authenticated private root staging under /run.')
control = P('/var/lib/scot-native-control')

def trusted(path, owners):
    for component in (*reversed(path.parents), path):
        st = component.lstat()
        if st.st_uid not in owners or st.st_mode & 0o022 or stat.S_ISLNK(st.st_mode):
            sys.exit('Unsafe ownership, mode or symlink: ' + str(component))

for name in ('activate.sh', 'control.py', 'check-isolation.py', 'login-gate.sh'):
    path = source / name
    trusted(path, (0,))
    if not path.is_file(): sys.exit('Not a regular installer file: ' + str(path))
trusted(control.parent, (0,))
# Only known pre-activation controllers can be migrated, before any probe or grant.
fresh = not os.path.lexists(control)
if fresh:
    control.mkdir(mode=0o700)
trusted(control, (0,))
upgrade = None
for name in ('control.py', 'check-isolation.py', 'login-gate.sh'):
    dst = control / name
    data = (source / name).read_bytes()
    if fresh:
        with dst.open('xb') as out:
            out.write(data)
        dst.chmod(0o700)
    else:
        trusted(dst, (0,))
        if not dst.is_file():
            sys.exit('Not a regular controller file: ' + str(dst))
        existing = dst.read_bytes()
        if existing != data:
            # Keep the narrower published gate until the administrator explicitly
            # adds storage-report. A normal reinstall must not expand access.
            if name == 'login-gate.sh' and hashlib.sha256(existing).hexdigest() == 'b42b28918c36bb817a5720a281f79a5b14aca18340dfbeacedae97f9abd07fcf':
                continue
            if name != 'control.py' or hashlib.sha256(existing).hexdigest() not in {
                '6a5101b58a5ba38bf067007f97e9be423baeb77bcb04c38e299154227ca80667',
                '2576b21ca9c9639c1261c071a3c1d819680d1d08d33fa3fbf7dda7905a00ca9a',
            }:
                sys.exit('Existing controller differs; manual administrator inspection required: ' + str(dst))
            upgrade = dst, data
if upgrade:
    lock = control / 'activate.lock'
    trusted(lock, (0,))
    with lock.open('r+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if ({p.name for p in control.iterdir()} != {'activate.lock', 'control.py', 'check-isolation.py', 'login-gate.sh'}
                or os.path.lexists('/etc/sudoers.d/scot-native-folds')
                or os.path.lexists('/run/scot-native-storage/scot-native-outputs')):
            sys.exit('Refusing controller upgrade after activation has progressed')
        dst, data = upgrade
        with tempfile.TemporaryDirectory(dir=control) as tmp:
            new = P(tmp) / dst.name
            new.write_bytes(data)
            new.chmod(0o700)
            os.replace(new, dst)
os.chdir('/')
os.execve('/usr/bin/python3', ['/usr/bin/python3', '-I', str(control / 'control.py'), 'activate'],
          {'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'})
PY
