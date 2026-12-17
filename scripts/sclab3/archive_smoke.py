"""One-time interactive administrator transfer. Never use the restricted runner key."""
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Support python3 -I (no user site, PYTHONPATH or cwd).

from archive_smoke_local import backup_volume, receive


def remote_command():
    # Send reviewed code in the exec request; leave stdin exclusively for the ACK.
    # Do not create or execute a script in the shared server home or /data.
    scope = (HERE / 'archive_smoke_scope.py').read_text()
    sender = (HERE / 'archive_smoke_remote.py').read_text()
    source = ('import sys,types\n'
              'm = sys.modules["archive_smoke_scope"] = types.ModuleType("archive_smoke_scope")\n'
              f'exec({scope!r}, m.__dict__)\n' + f'exec({sender!r})')
    return 'cd / && exec /usr/bin/python3 -ISB -c ' + shlex.quote(source)


def main():
    if len(sys.argv) != 1 or not sys.stdin.isatty():
        sys.exit('Run without arguments in your local interactive terminal.')
    with backup_volume() as volume:
        # SSH may prompt on the local /dev/tty, never on the binary protocol stream.
        argv = ['ssh', '-T', '-a', '-x', '-o', 'ClearAllForwardings=yes',
                '-o', 'StrictHostKeyChecking=yes', '-o', 'ControlPath=none',
                '-o', 'ControlMaster=no', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30',
                'user@165.132.172.62', remote_command()]
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as ssh:
            try:
                receipt = receive(volume, ssh.stdout, ssh.stdin)
                ssh.stdin.close()
                if ssh.wait() != 0:
                    raise RuntimeError('SSH closed without a clean exit')
            finally:
                if ssh.poll() is None:
                    ssh.terminate()
    print(f"ARCHIVE_OK: removed={receipt['removed']} | /data available={receipt['available_bytes'] / 2**30:.2f} GiB")


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, OSError, ValueError, RuntimeError, EOFError) as exc:
        sys.exit(f'ARCHIVE_STOPPED: {exc}. Keep the backup. If deletion had begun, inspect the receipt/log before retrying.')
