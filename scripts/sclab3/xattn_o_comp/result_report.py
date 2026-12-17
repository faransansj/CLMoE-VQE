"""Run the canonical offline report under the hash-checked campaign CPython, never the caller's arithmetic."""
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zlib

from watchdog_evidence import FOLDS, MANIFEST, TASKS
from wire import need

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[2]/'artifacts/sclab3/xattn-o-comp'
INTERPRETER = 'python/bin/python3.10'
PROTOCOL = 'scripts/sclab3/xattn_o_comp/protocol.py'
METRICS = 'ours_core/metrics.py'
# Exact files consumed by the frozen protocol.aggregate, plus its five summaries.
FOLD_FILES = ('summary.json','population.json','first-optimizer-step.json','training.json','strict-reload.json',
              'validation-selection.json','val-decisions.jsonl.gz','frozen.json','evaluation.json',
              *(f'decisions-{i:02}.jsonl.gz' for i in range(len(TASKS))))


class ScientificMismatch(ValueError):
    """Intact, scoped PASSED archive whose scientific receipts disagree. Not a verified result."""


class _DigestReader:
    def __init__(self, source):
        self.source = source
        self.hash = hashlib.sha256()

    def read(self, size):
        data = self.source.read(size)
        self.hash.update(data)
        return data


class _TarReader:
    """Track the actual decompressed end, including bytes tarfile reads ahead."""
    def __init__(self, source):
        self.source = source
        self.size = self.last_nonzero_end = 0

    def read(self, size):
        data = self.source.read(size)
        nonzero = len(data.rstrip(b'\0'))
        if nonzero:
            self.last_nonzero_end = self.size + nonzero
        self.size += len(data)
        return data


def _stage(archive_path, root, staging_error):
    controls = {'control/sealed.json','control/queue.json'}
    wanted = controls | {'runs/aggregate.json'} | {f'runs/{f}/{n}' for f in FOLDS for n in FOLD_FILES}
    seen, scope = set(), {}
    with archive_path.open('rb') as compressed:
        hashed = _DigestReader(compressed)
        with gzip.GzipFile(fileobj=hashed, mode='rb') as gz:
            reader = _TarReader(gz)
            with tarfile.open(fileobj=reader, mode='r|', bufsize=256*1024) as tar:
                for entry in tar:
                    parts = entry.name.split('/')
                    need(entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not entry.sparse
                         and entry.size>=0
                         and len(parts)>=2 and parts[0] in ('control','logs','runs')
                         and all(s not in ('','.','..') for s in parts) and entry.name not in seen,
                         'Unsafe or duplicate result archive member: '+entry.name[:200])
                    seen.add(entry.name)
                    if entry.name not in wanted:
                        continue  # Never copy or unpickle weights, execute native scripts, or follow links.
                    limit = (512<<20) if parts[-1] == 'training.json' or parts[-1].endswith('.gz') else (8<<20)
                    need(entry.size<=limit,'Invalid evidence size: '+entry.name)
                    with tar.extractfile(entry) as src:
                        if entry.name in controls:
                            data=src.read()
                            need(len(data)==entry.size,'Incomplete control member: '+entry.name)
                            scope[entry.name]=json.loads(data)
                        if staging_error is None:
                            path=root/entry.name
                            try:
                                path.parent.mkdir(parents=True,exist_ok=True)
                                with path.open('xb') as dst:
                                    if entry.name in controls:dst.write(data)
                                    else:shutil.copyfileobj(src,dst,1<<20)
                                need(path.stat().st_size==entry.size,'Incomplete evidence member: '+entry.name)
                            except OSError as exc:
                                # Continue checking the remaining archive: a full receipt may
                                # survive a *local* evidence-staging failure. gzip errors never qualify.
                                if isinstance(exc,gzip.BadGzipFile):raise
                                staging_error=exc
                end = tar.offset  # padded end of the last parsed member, before both zero blocks
            while reader.read(1<<20):  # checks gzip CRC/ISIZE even after tarfile stopped on a zero block
                pass
            need(reader.last_nonzero_end <= end and reader.size >= end+1024 and reader.size%512 == 0,
                 'Invalid tar terminator, truncated archive or unexpected trailing data')
    seal=scope.get('control/sealed.json'); queue=scope.get('control/queue.json')
    need(isinstance(seal,dict) and seal.get('sha256')==MANIFEST and isinstance(queue,dict)
         and queue.get('manifest')==MANIFEST and isinstance(queue.get('folds'),dict)
         and set(queue['folds'])==set(FOLDS),'Wrong result archive seal or folds')
    return hashed.hash.hexdigest(),staging_error


def _runtime():
    raw = (ASSETS/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError('Wrong local campaign runtime manifest')
    entries = json.loads(raw)['entries']; root = ASSETS/'payload'
    # Only the relocated standard library, frozen scientific sources and readiness are needed.
    # No third-party site, models, or GPU packages. -I -S excludes site/cwd; no unpinned zip.
    if os.path.lexists(root/'python/lib/python310.zip'):
        raise ValueError('Unexpected archive on sealed Python import path')
    for name, record in entries.items():
        if not (name==INTERPRETER or name.startswith(('python/lib/python3.10/','python/lib/libpython',
                                                       'scripts/','ours_core/','artifacts/'))):
            continue
        path = root/name
        if 'link' in record:
            if os.readlink(path) != record['link']:
                raise ValueError('Wrong sealed runtime link: '+name)
        elif path.resolve()!=path or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Changed local campaign runtime asset: '+name)
    return root/INTERPRETER, {k:entries[k]['sha256'] for k in (INTERPRETER,PROTOCOL,METRICS)}


def write_report(archive_path, report_path, *, on_received=None) -> bool:
    """A scope-checked transport receipt precedes (and never implies) scientific acceptance."""
    archive, report = Path(archive_path).absolute(), Path(report_path).absolute()
    need(archive.resolve()!=report.resolve(),'Report must not replace archive')
    with ExitStack() as stack:
        root=staging_error=None
        try:
            root=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='sclab3-verify-',dir=report.parent)))
        except OSError as exc:
            staging_error=exc  # Still validate the transport and its two in-memory control records.
        try:
            digest,staging_error=_stage(archive,root,staging_error)
        except (EOFError,tarfile.TarError,zlib.error) as exc:
            raise ValueError(f'Invalid result archive: {exc}') from exc
        if on_received is not None:on_received()
        if staging_error is not None:raise staging_error
        return _run_pinned(root,digest,report)


def _run_pinned(root,digest,report):
    exe, hashes = _runtime()
    work=str(root)
    # -B prevents writes; private pycache_prefix also prevents loading stale bytecode.
    cmd = [str(exe),'-ISB','-X','pycache_prefix='+work+'/pycache',str(HERE/'result_report_worker.py'),
           work,digest,str(report),json.dumps(hashes)]
    child = subprocess.run(cmd,cwd=work,env={'LC_ALL':'C'},stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if child.returncode in (0, 1) and child.stdout.strip() in ('VERIFIED','DIAGNOSTIC'):
        if (child.returncode==0) == (child.stdout.strip()=='VERIFIED'):
            return child.returncode==0
    message = child.stderr.strip() or f'Sealed local verifier failed (exit {child.returncode})'
    if child.returncode==3:
        raise ScientificMismatch(message)
    raise ValueError(message)
