"""Stage raw files before a CPU slot is available; never issue a paired summary here."""
import gzip
import hashlib
import json
from pathlib import Path
import shlex

from archive_evidence import preserve
from recover import DEST, fetch, ssh


def raw_json(root, path):
    dst = DEST / (str(path) + '.gz')
    if dst.exists():
        return json.loads(gzip.decompress(dst.read_bytes()))
    remote = shlex.quote(str(root / path))
    data = ssh(f'if test -s {remote}; then cat -- {remote}; fi')
    if not data:
        return None
    try:
        row = json.loads(data)
    except json.JSONDecodeError:
        return None  # Native writer has not published a complete JSON document yet.
    if row.get('ok') is not True:
        raise RuntimeError('Unsuccessful raw native artifact: ' + str(path))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('xb') as handle:
        handle.write(gzip.compress(data, compresslevel=6, mtime=0))
    print('PREFETCH', path, hashlib.sha256(data).hexdigest(), flush=True)
    return row


def main():
    ledger = json.loads((DEST / 'submissions-node24.json').read_text()); root = Path(ledger['root'])
    for name, stream in ledger['streams'].items():
        if stream['scope'] != 'full':
            continue
        run = Path('runs') / name
        provenance = raw_json(root, run / 'provenance.json')
        if provenance is None:
            continue
        for key, digest in provenance['json_artifacts_sha256'].items():
            if 'results_matrix' in key or key.startswith('warm_init_'):
                fetch(root, run / 'snap' / key, digest)
        reload_dir = run.with_name(name + '-reload')
        receipt = raw_json(root, reload_dir / 'provenance.json')
        if receipt is not None:
            if receipt.get('exact') is not True or receipt['result_artifact'] != 'reload.json':
                raise RuntimeError('Expected native strict reload artifact: ' + name)
            preserve(root, reload_dir / 'reload.json', receipt['result_sha256'])


if __name__ == '__main__':
    main()
