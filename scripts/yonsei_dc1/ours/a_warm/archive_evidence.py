"""Keep full training/reload rows and exact ordered IDs locally with their collector SHA-256."""
import gzip
import hashlib
import json
from pathlib import Path
import shlex

from recover import DEST, ssh


def preserve(root, relative, expected):
    dst = DEST / (str(relative) + '.gz')
    if dst.exists():
        raw = gzip.decompress(dst.read_bytes())
    else:
        raw = ssh('cat -- ' + shlex.quote(str(root / relative)))
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'{relative}: content differs from collector SHA-256')
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as out:
            out.write(gzip.compress(raw, compresslevel=6, mtime=0))
        print('ARCHIVED', relative, expected, flush=True)


def main():
    root = Path(json.loads((DEST / 'submissions-node24.json').read_text())['root'])
    for ds, meta in json.loads((DEST / 'preparation.json').read_text())['datasets'].items():
        preserve(root, Path(f'readiness-{ds}.json'), meta['new_sha256'])
    for path in sorted(DEST.glob('summary-A-*.json')):
        summary = json.loads(path.read_text())
        report, = summary['runs']
        if summary['ok'] is not True or report['profile']['scope'] != 'full':
            continue
        run = Path(report['run']).relative_to(root)
        preserve(root, run / 'provenance.json', report['provenance_sha256'])
        preserve(root, run.with_name(run.name + '-reload') / 'reload.json', summary['pairing']['reload_sha256'])


if __name__ == '__main__':
    main()
