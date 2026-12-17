"""Run as the constrained job UID before *any* uploaded worker code, on every start."""
import errno
import os
from pathlib import Path
import re
import socket
import stat
import tempfile


def require(ok, message):
    if not ok:
        raise SystemExit('Isolation refused: ' + message)


require(61184 <= os.geteuid() <= 65519, 'expected dedicated systemd dynamic UID')
require(os.getegid() == int(os.environ['SCOT_LOGIN_GID']) and not (set(os.getgroups()) - {os.getegid()}), 'unexpected service group')
status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
require(int(status['CapEff'], 16) == int(status['CapBnd'], 16) == 0 and int(status['NoNewPrivs']) == 1, 'capabilities')
require(not Path('/proc/1/status').exists(), 'host processes visible')
for ns in ('net', 'ipc'):
    require(os.stat('/proc/self/ns/' + ns).st_ino != int(os.environ['SCOT_HOST_' + ns.upper()]), 'host ' + ns + ' namespace')
require({line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]} == {'lo'}, 'non-loopback interface')
with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    s.listen(1)
    with socket.create_connection(s.getsockname(), timeout=3):
        s.accept()[0].close()
for p in ('/data', '/home/user', '/run/docker.sock', '/run/systemd/private', '/run/dbus/system_bus_socket', '/var/lib/scot-native-control'):
    require(not os.path.exists(p), 'host path visible: ' + p)
for p in ('/', '/usr/bin', '/usr/lib', '/opt/scot', '/opt/scot/runtime', '/opt/scot/base-packages', '/opt/scot/ready'):
    require(os.statvfs(p).f_flag & os.ST_RDONLY, 'writable runtime mount: ' + p)
for p, mode in (('/opt/scot/env/bin/python', os.X_OK), ('/opt/scot/base-packages/torch/__init__.py', os.R_OK)):
    require(os.access(p, mode), 'service lacks access to ' + p)
for p in ('/work', '/tmp', '/dev/shm'):
    with tempfile.TemporaryFile(dir=p) as f:
        f.write(b'private write check')
require(os.stat('/dev/shm').st_dev != int(os.environ['SCOT_HOST_SHM_DEV']), 'host /dev/shm')
minor = os.environ['SCOT_GPU_MINOR']
paths = {p.name for p in Path('/dev').glob('nvidia*')}
require(paths == {'nvidia' + minor, 'nvidiactl', 'nvidia-uvm'}, 'unexpected GPU nodes: ' + repr(paths))
st = os.stat('/dev/nvidia' + minor)
require(stat.S_ISCHR(st.st_mode) and os.minor(st.st_rdev) == int(minor), 'GPU minor mapping')
# A root-provisioned real char inode, same GPU major but a non-allowed minor.
# ENOENT, ENODEV, DAC failure etc. are not proof that cgroup-device BPF is enforcing.
try:
    fd = os.open('/denied-gpu-device', os.O_RDONLY | os.O_NONBLOCK)
except OSError as exc:
    require(exc.errno == errno.EPERM, 'device cgroup negative probe: ' + str(exc))
else:
    os.close(fd)
    raise SystemExit('Isolation refused: unassigned GPU device allowed')
require(re.fullmatch(r'[0-9a-f]{32}', os.environ.get('INVOCATION_ID', '')), 'missing systemd invocation')
print('PROCESS_NETWORK_MOUNT_DEVICE_ISOLATION_OK', flush=True)
