"""Authenticated local bootstrap, sent as sudo /usr/bin/python3 -ISB -c SOURCE REPORT64 GATE64."""
import base64
import fcntl
import hashlib
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess
import sys
import tempfile


CONTROL = Path('/var/lib/scot-native-control')
GATE = Path('/usr/local/sbin/scot-runner-gate')
FOLD_RULE = Path('/etc/sudoers.d/scot-native-folds')
REPORT_RULE = Path('/etc/sudoers.d/scot-storage-report')
REPORT = CONTROL / 'storage-report.py'
REPORT_CMD = ('/usr/bin/python3', '-ISB', str(REPORT))
RULE_BYTES = ('scot-runner ALL=(user) NOPASSWD: NOSETENV: ' + ' '.join(REPORT_CMD) + '\n').encode()
OLD_GATE_SHA256 = 'b42b28918c36bb817a5720a281f79a5b14aca18340dfbeacedae97f9abd07fcf'
CONTROL_SHA256 = 'c0d46769a042368e0fd327100c2edf68036ababf084cfa705ca694f628aaeb8c'
KEY_FINGERPRINT = 'mA1VIeMpax9OM0EiQIParjFq7cWWOHeJmEJDgGSdzwg'
ENV = {'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def trusted_dirs(directory):
    for path in (*reversed(directory.parents), directory):
        st = path.lstat()
        require(stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022,
                'unsafe directory: ' + str(path))


def file_info(path, mode=None, optional=False):
    trusted_dirs(path.parent)
    try:
        st = path.lstat()
    except FileNotFoundError:
        if optional:
            return None
        raise
    require(stat.S_ISREG(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o7022
            and (mode is None or stat.S_IMODE(st.st_mode) == mode), 'unsafe file: ' + str(path))
    return st


def check_account():
    admin, runner = (pwd.getpwnam(name) for name in ('user', 'scot-runner'))
    require(os.getuid() == os.geteuid() == 0 and os.uname().nodename.split('.')[0] == 'user-G5500-V7'
            and os.environ.get('SUDO_USER') == 'user' and os.environ.get('SUDO_UID') == str(admin.pw_uid)
            and admin.pw_uid != 0, 'expected the SCLAB3 administrator using sudo')
    require(runner.pw_shell == str(GATE) and runner.pw_dir == '/var/lib/scot-runner'
            and runner.pw_uid not in (0, admin.pw_uid) and runner.pw_gid not in (0, admin.pw_gid)
            and set(os.getgrouplist('scot-runner', runner.pw_gid)) == {runner.pw_gid},
            'unexpected restricted login account')
    keys = Path(runner.pw_dir) / '.ssh/authorized_keys'
    file_info(keys)
    key = re.fullmatch(rb'restrict,command="scot-status-gate" ssh-ed25519 ([A-Za-z0-9+/=]+)(?: [^\r\n]*)?\n?',
                       keys.read_bytes())
    require(key is not None, 'expected a single restricted key')
    digest = hashlib.sha256(base64.b64decode(key[1], validate=True)).digest()
    require(base64.b64encode(digest).decode().rstrip('=') == KEY_FINGERPRINT, 'unexpected restricted key')


def check_controller():
    require(stat.S_IMODE(CONTROL.lstat().st_mode) == 0o711, 'controller is not in its enabled mode')
    controller = CONTROL / 'control.py'
    file_info(controller, 0o755)
    require(hashlib.sha256(controller.read_bytes()).hexdigest() == CONTROL_SHA256, 'unrecognized controller')
    marker = CONTROL / 'enabled'
    file_info(marker, 0o600)
    require(marker.read_bytes() == b'positive GPU and negative isolation checks passed\n', 'unexpected enable marker')
    file_info(FOLD_RULE, 0o440)  # activation also leaves a root-owned staging hard link
    cmds = ['status', 'logs', *(f'logs G{i}' for i in range(5)), *(f'start-fold G{i}' for i in range(5))]
    allowed = ', '.join(str(controller) + ' ' + cmd for cmd in cmds)
    require(FOLD_RULE.read_bytes() == f'scot-runner ALL=(root) NOPASSWD: NOSETENV: {allowed}\n'.encode(),
            'unexpected existing fold policy')


def run(*argv):
    subprocess.run(argv, check=True, cwd='/', env=ENV, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=60)


def publish(path, data, mode, gid=0, replace=False, validate_policy=False):
    # Staging names in sudoers.d contain a dot and are ignored by @includedir.
    # All targets are under checked, root-only writable parents; gates also share the activation lock.
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
            out.flush()
            os.fchown(out.fileno(), 0, gid)
            os.fchmod(out.fileno(), mode)
            os.fsync(out.fileno())
        if validate_policy:
            run('/usr/sbin/visudo', '-cf', tmp)
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)  # never clobber a preexisting helper or grant
    finally:
        Path(tmp).unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def install(report, gate):
    check_controller()
    # Validate ALL four destinations before modifying any. A stopped install can
    # leave either gate at its old bytes, or an exact helper/rule already present.
    gates = []
    for path, mode in ((CONTROL / 'login-gate.sh', 0o700), (GATE, 0o755)):
        st = file_info(path, mode)
        existing = path.read_bytes()
        if existing != gate:
            require(hashlib.sha256(existing).hexdigest() == OLD_GATE_SHA256, 'unrecognized gate: ' + str(path))
            gates.append((path, mode, st.st_gid))
    helper = file_info(REPORT, 0o644, optional=True)
    rule = file_info(REPORT_RULE, 0o440, optional=True)
    require(helper is None or (helper.st_gid == 0 and REPORT.read_bytes() == report), 'unrelated storage helper')
    require(rule is None or (rule.st_gid == 0 and REPORT_RULE.read_bytes() == RULE_BYTES and helper is not None),
            'unrelated or incomplete storage sudoers rule')
    run('/usr/sbin/visudo', '-c')
    if helper is None:
        publish(REPORT, report, 0o644)
    # Exactly the command that would be authorized. Never run report code as root.
    run('/usr/bin/sudo', '-n', '-u', 'user', '--', *REPORT_CMD)
    if rule is None:
        publish(REPORT_RULE, RULE_BYTES, 0o440, validate_policy=True)
    for path, mode, gid in gates:  # activate the login shell only after its support files are ready
        publish(path, gate, mode, gid=gid, replace=True)


def main():
    require(len(sys.argv) == 3, 'expected locally authenticated report and gate payloads')
    report, gate = (base64.b64decode(arg, validate=True) for arg in sys.argv[1:])
    require(report and gate, 'empty payload')
    os.chdir('/')
    os.umask(0o077)
    check_account()
    lock = CONTROL / 'activate.lock'
    file_info(lock, 0o600)
    with lock.open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        install(report, gate)
    print('STORAGE_REPORT_ENABLED: fixed read-only report; no jobs changed.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        sys.exit('SCOT_REFUSED: ' + str(exc))
