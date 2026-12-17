"""Collect one sealed SCLAB3 Ours archive; --local only verifies files already returned."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile

from operator_cli import ART, HERE, SSH
from watchdog import PIN, bootstrap
from wire import need


def remote_program(assets=ART):
    # Never execute a mutable receiver from a server checkout. Use exactly the frozen fetch code.
    rel = 'scripts/sclab3/xattn_o_comp/receiver.py'
    modules = bootstrap(assets)
    manifest = (assets / 'manifest.json').read_bytes()
    need(hashlib.sha256(manifest).hexdigest() == PIN, 'Wrong local frozen manifest')
    receiver = (assets / 'payload' / rel).read_bytes()
    need(hashlib.sha256(receiver).hexdigest() == json.loads(manifest)['entries'][rel]['sha256'], 'Wrong sealed receiver')
    return (modules + "m=types.ModuleType('receiver');sys.modules['receiver']=m;"
            + f"exec(compile({receiver!r},'<sealed receiver>','exec'),m.__dict__)\n"
            + (HERE / 'collect_remote.py').read_text() + '\nterminal_collect()\n')


def run(local):
    from result_report import write_report
    archive = ART / 'results.tar.gz'
    quarantine = ART / 'results.unverified.tar.gz'
    report = ART / 'results-report.json'
    fd = os.open(ART, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another local collection/verification is active; no second connection opened') from None
        # Prefer canonical bytes. Never replace either path or make a connection when
        # a local handback is available, even if that handback ultimately proves invalid.
        existing = next((p for p in (archive, quarantine) if os.path.lexists(p)), None)
        if existing is not None:
            st = existing.lstat()
            need(stat.S_ISREG(st.st_mode), f'Not a regular archive: {existing}')
            if existing == quarantine:
                need(st.st_uid == os.getuid() and not st.st_mode & 0o077, 'Expected private operator-owned unverified archive')
        elif local:
            raise ValueError(f'No archive at {archive} or {quarantine}; --local never connects')
        with tempfile.TemporaryDirectory(dir=ART, prefix='.collect-') as tmp:
            # tmp is private and on the same filesystem as both publication paths.
            source = existing or Path(tmp) / archive.name
            if not existing:
                argv = SSH + [shlex.join(['/usr/bin/python3', '-ISB', '-c', remote_program()])]
                with os.fdopen(os.open(source, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
                    subprocess.run(argv, check=True, stdin=subprocess.DEVNULL, stdout=out)  # ssh prompts on the controlling tty
                    os.fsync(out.fileno())
                    before = os.fstat(out.fileno())
            else:
                before = st
            checked = Path(tmp) / report.name
            def unchanged(path):
                after = path.lstat()
                return os.path.samestat(before, after) and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)

            received = False
            def retain_intake():
                nonlocal received
                need(unchanged(source), 'Archive changed during intake')
                if existing is None:
                    os.link(source, quarantine, follow_symlinks=False)
                    os.fsync(fd)
                    need(unchanged(quarantine), 'Unverified archive changed during publication')
                received = True
                print(f'Received for verification: {existing or quarantine}; offline retry: collect_results.py --local', file=sys.stderr, flush=True)

            need(unchanged(source), 'Archive changed before intake')
            passed = write_report(source, checked, on_received=retain_intake)
            need(received and unchanged(source), 'Archive was not received intact')
            need(type(passed) is bool and checked.is_file(), 'Missing verifier verdict')
            if existing != archive:
                os.link(source, archive)  # Never overwrite a competing fetch, even outside our local lock.
            try:
                os.link(checked, report)
            except FileExistsError:
                # An offline repeat may regenerate exactly the same report; never replace another one.
                saved = report.lstat()
                need(stat.S_ISREG(saved.st_mode) and saved.st_size == checked.stat().st_size and checked.read_bytes() == report.read_bytes(),
                     f'Existing report differs; left untouched: {report}')
            os.fsync(fd)
            if existing is None and unchanged(quarantine):
                # Only our own transient link. Leave a previously existing quarantine alias intact.
                quarantine.unlink()
                os.fsync(fd)
        print(f'{"VERIFIED" if passed else "NOT VERIFIED (diagnostic)"}: {archive}\nReport: {report}')
        return 0 if passed else 1
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local', action='store_true', help='Never connect; verify the canonical archive locally')
    args = ap.parse_args()
    try:
        return run(args.local)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        # CalledProcessError.__str__ would include the entire embedded program.
        why = f'SSH/remote collection exited {exc.returncode}' if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f'No verified handback: {why}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
