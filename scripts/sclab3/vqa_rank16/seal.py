"""Freeze the small VQAv2 rank-16 launch payload on the workstation, not its large input assets."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from transfer import CAMPAIGN, file_sha, regulars, require, verify

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / 'artifacts/sclab3/vqa-rank16-20261201'
BUNDLE = ART / 'bundle'


def stage_modules():
    needed = {'allocation.py', 'assets.py', 'remote.py', 'science.py', 'transfer.py', 'export_run.py'}
    source = [*HERE.glob('science*.py'), *HERE.glob('assets*.py'), *HERE.glob('remote*.py'),
              *(HERE / n for n in ('allocation.py', 'transfer.py', 'export_run.py')),
              HERE.parent / 'xattn_o_v1/preflight.py']
    require(needed <= {p.name for p in source if p.is_file()}, 'missing scientific or admission driver')
    require(BUNDLE.is_dir(), 'first run assets.py prepare')
    for p in source:
        dst = BUNDLE / p.name
        require(not dst.is_symlink(), 'unexpected script link: ' + str(dst))
        if not dst.exists() or file_sha(dst) != file_sha(p):
            shutil.copyfile(p, dst)


def freeze():
    if (ART / 'operator-events').exists():
        raise ValueError('operator already used this release; refusing to change its inputs')
    stage_modules()
    files = [(n, p) for n, p in regulars(BUNDLE) if n != 'SHA256SUMS']
    historical_control = ('controls/artifacts/yonsei-dc1/first-task-capacity-20261126/'
                          'vqav2-r16-2915292/snap/ours_stage_00_q_recognition.pth')
    require(len(files) < 4096 and sum(p.stat().st_size for _, p in files) < (256 << 20)
            and all(n == historical_control or p.suffix not in ('.h5', '.pth', '.safetensors', '.bin') for n, p in files),
            'refusing to package datasets or model weights other than the first-task reference')
    require(not any('__pycache__' in p.parts or p.suffix == '.pyc' for _, p in files), 'bytecode in staging tree')
    sums = ''.join(f'{file_sha(p)}  {n}\n' for n, p in files).encode()
    pin = hashlib.sha256(sums).hexdigest()
    (BUNDLE / 'SHA256SUMS').write_bytes(sums)
    files.append(('SHA256SUMS', BUNDLE / 'SHA256SUMS'))
    header = dict(campaign=CAMPAIGN, manifest_sha256=pin, members=len(files),
                  unpacked_bytes=sum(p.stat().st_size for _, p in files))
    verify(BUNDLE, header)
    archive = ART / f'launch-{pin}.tar.gz'
    with tempfile.NamedTemporaryFile(dir=ART, prefix='.package-') as tmp:
        with gzip.GzipFile(filename='', fileobj=tmp, mode='wb', mtime=0, compresslevel=3) as gz, tarfile.open(fileobj=gz, mode='w|') as tf:
            for n, p in files:
                info = tarfile.TarInfo(n)
                info.mode, info.size = 0o600, p.stat().st_size
                with p.open('rb') as f:
                    tf.addfile(info, f)
        tmp.flush()
        h = file_sha(Path(tmp.name))
        if archive.exists():
            require(file_sha(archive) == h, 'archived release differs')
        else:
            os.link(tmp.name, archive)
        header.update(size_bytes=archive.stat().st_size, archive_sha256=h)
    # Only this workstation's unsubmitted build pointer is updated, never an issued remote seal.
    with tempfile.NamedTemporaryFile(dir=ART, mode='w', delete=False) as f:
        json.dump(header, f, indent=2)
        f.write('\n')
    os.replace(f.name, ART / 'release.json')
    return header


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=2))
