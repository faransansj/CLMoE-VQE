"""Authenticate, never install, the offline VQAv2 rank-16 inputs. No network or GPU use."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

READY = '26b47bdfa7cb992a9f52b2361654c598a13ac57a9b4f106b3e5fa5290b70bcd1'
REF = 'd3b522ec832526b9bb5d495f0817dece5a6d4bbcf5708089e5833363b95918e2'
LAUNCH = '88b0194975e27321001446e17819673bb8e1b611b17a579a8cbf11626204a75c'
RUNTIME = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
EX = {'scot-dc1-train-download-yazzxpc7': 'f8b45944fb4d4c3055ceb29f9cba65ab0d0eaf0a4cfb3bb9f7b5e8c908cdc202',
      'scot-dc1-eval-download-ot_4qs1e': '2fc08dcfc26df7f6dd316600076efc45c4de042fb1e992815b9116b4b7114231'}
INIT = 'ec94a84ebeab59ee887f1a0068cde182c8a886193ef0aacd540703b0103853f6'
PROV = 'a998569196fa7eb8b02efcc6aa008189eac4ac0ad3eda8022a73319e96cdc6bd'
WARM = 'artifacts/yonsei-dc1/improvements-20261120/a'
CAP = 'artifacts/yonsei-dc1/first-task-capacity-20261126/vqav2-r16-2915292'
REMOTE = Path('/data/midori/ours-vqa-rank16-66666-v1')
OLD_PAYLOAD = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
ART = Path('artifacts/sclab3/vqa-rank16-20261201')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pin(path, digest):
    data = path.read_bytes()
    actual = sha(data)
    require(actual == digest, f'SHA256 mismatch: {path}: expected {digest}, actual {actual}')
    return data


def file_identity(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def pin_file(path, digest, size=None):
    """Fail on size/content drift as well as replacement during a streaming read."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as f:
        before = os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode), f'not a regular file: {path}')
        require(size is None or before.st_size == size,
                f'size mismatch: {path}: expected {size}, actual {before.st_size}')
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
        actual = h.hexdigest()
        require(actual == digest, f'SHA256 mismatch: {path}: expected {digest}, actual {actual}')
        after = path.stat()
        require(file_identity(before) == file_identity(after), f'file changed while authenticating: {path}')
    return before


def json_pin(path, digest):
    return json.loads(read_pin(path, digest))


def source_lists(bundle):
    ref = json_pin(bundle/'references.json', REF)
    ready = json_pin(bundle/'readiness-vqav2.json', READY)
    base = ref['rank8']
    require(ready['ok'] and ready['files_sha256'] == base['source_files_sha256'] and
            ready['model_files_sha256'] == base['model_files_sha256'], 'readiness/reference disagreement')
    return ready, ref


def static(bundle):
    ready, ref = source_lists(bundle)
    for row in read_pin(bundle/'controls/launch.sha256', LAUNCH).decode().splitlines():
        digest, key = row.split('  ')
        pin_file(bundle/key, digest)
    lists = [('source', ready['files_sha256']), ('tools', ref['rank8']['runtime_tools_sha256']),
             ('calibration-code', ref['rank8']['calibration_code']), ('controls', ref['sources'])]
    for prefix, table in lists:
        for key, digest in table.items():
            pin_file(bundle/prefix/key, digest)
    pin_file(bundle/'controls/r16-initialization.json', INIT)
    packed = read_pin(bundle/'controls/rank8-provenance.json.gz', PROV)
    raw = gzip.decompress(packed)
    summary_path = WARM+'/summary-A-VQA-STD.json'
    record, = json_pin(bundle/'controls'/summary_path, ref['sources'][summary_path])['runs']
    require(sha(raw) == record['provenance_sha256'], 'rank8 provenance differs from certified summary')
    rank8 = json.loads(raw)
    r16_path = CAP+'/provenance.json'
    first = json_pin(bundle/'controls'/r16_path, ref['sources'][r16_path])
    keys = ('env_freeze', 'python', 'transformers', 'torch')
    require(all(rank8[k] == first[k] for k in keys), 'historical rank8/rank16 runtime differs')
    return ready, {k: rank8[k] for k in keys}


def inputs(bundle, ready, local, *, hash_content=True):
    exports = {}
    for name, digest in EX.items():
        for item in json_pin(bundle/'controls'/name/'export-manifest.json', digest)['files']:
            key = item['path']
            if key.startswith(('datasets/', 'models/')):
                require(key not in exports, f'duplicate asset {key}')
                exports[key] = (name, item)
    # Match every data entry, including *both* whole COCO HDF5 files; dates/version
    # strings are not an identity. Model pins are separate in the warm readiness.
    table = {k.split('/bundle/', 1)[1]: (v['sha256'], v['size']) for k,v in ready['inputs'].items()}
    require(len(table) == len(ready['inputs']) == 41, 'expected 41 dataset inputs')
    models = {'models/t5-base/'+k: v for k,v in ready['model_files_sha256'].items()}
    require(len(models) == 5 and set(exports) == table.keys() | models.keys(), 'export closure differs from readiness')
    inventory = {}
    for key, (name, row) in exports.items():
        digest, size = row['sha256'], row['bytes']
        require((table.get(key) == (digest, size)) if key in table else (models[key] == digest),
                f'export/readiness mismatch: {key}')
        if local:
            root = bundle.parent.parent/name/'bundle'
            path = root/key
            allowed = (root.resolve(strict=True),)
        else:
            path = Path(row['source'])  # Only from the two pinned original SCLAB3 export manifests.
            allowed = (Path('/home/user/midori'), Path('/data/midori'))
        actual = path.resolve(strict=True)
        require(any(actual.is_relative_to(root) for root in allowed), f'input outside approved roots: {path} -> {actual}')
        if hash_content:
            s = pin_file(actual, digest, size)
        else:
            with os.fdopen(os.open(actual, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as f:
                s = os.fstat(f.fileno())
                require(stat.S_ISREG(s.st_mode) and s.st_size == size, f'expected readable regular {size}-byte file: {path}')
        require(path.resolve(strict=True) == actual, f'input link changed: {path}')
        inventory[key] = {'path': str(actual), 'sha256': digest, 'bytes': size, 'export': name, 'stat': file_identity(s)}
    return inventory


def package_diff(old, new):
    def mapping(lines):
        result = dict(s.split('==', 1) for s in lines)
        require(len(result) == len(lines), 'duplicate package name in freeze')
        return result
    a, b = mapping(old), mapping(new)
    return {k: {'historical': a.get(k), 'actual': b.get(k)} for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}


def packages(bundle, local, historical):
    spec = json_pin(bundle/'controls/runtime-manifest.json', RUNTIME)
    payload = bundle.parent.parent/'xattn-o-comp/payload' if local else OLD_PAYLOAD
    require(payload.resolve(strict=True) == payload, f'unexpected runtime payload target: {payload}')
    expected = {k: v for k,v in spec['entries'].items() if k.startswith(('site/', 'python/'))}
    # Extra Python source/extensions/.pth hooks must not get imported. Old __pycache__
    # may be present: the isolated interpreter and the training worker use a fresh
    # (unpopulated) bytecode prefix and -B; don't delete or trust those old caches.
    for tree in ('python', 'site'):
        def onerror(err):
            raise err
        for d, dirs, files in os.walk(payload/tree, onerror=onerror):
            folder = Path(d)
            for name in files + [x for x in dirs if (folder/x).is_symlink()]:
                entry = folder/name
                key = str(entry.relative_to(payload))
                if key not in expected:
                    require(folder.name == '__pycache__' and name.endswith('.pyc') and
                            not entry.is_symlink() and entry.is_file(), f'unsealed runtime entry: {entry}')
    for key, item in expected.items():
        entry = payload/key
        if 'link' in item:
            require(entry.is_symlink() and os.readlink(entry) == item['link'] and
                    entry.resolve(strict=True).is_relative_to(payload), f'unexpected runtime link: {entry}')
        else:
            require(not entry.is_symlink() and entry.resolve(strict=True) == entry, f'unexpected runtime alias: {entry}')
            pin_file(entry, item['sha256'], item['bytes'])
    py = payload/'python/bin/python3.10'
    cache = bundle/'unused-bytecode-cache'
    require(not cache.exists(), 'fresh bytecode prefix already populated')
    # Use the isolated native interpreter for its actual distribution freeze.
    # Transformers' __init__ creates a cache; avoid it in this read-only check.
    # Torch's pinned, dependency-free version module identifies its CUDA build.
    code = '''import importlib.metadata as m, json, platform, runpy
t = runpy.run_path(str(m.distribution("torch").locate_file("torch/version.py")))
print(json.dumps(dict(python=platform.python_version(), torch=t["__version__"], cuda=t["cuda"],
    transformers=m.version("transformers"), env_freeze=sorted(d.metadata['Name']+'=='+d.version for d in m.distributions()))))'''
    env = {k: os.environ[k] for k in ('NIX_LD', 'NIX_LD_LIBRARY_PATH') if k in os.environ}
    env.update(PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='', HOME='/nonexistent')
    current = json.loads(subprocess.check_output([str(py), '-IB', '-X', f'pycache_prefix={cache}', '-c', code], env=env, text=True))
    require(current['env_freeze'] == sorted(spec['packages']), 'native runtime freeze differs from sealed SCLAB3 payload')
    require(current['cuda'] == '12.1' and all(current[k] == historical[k] for k in ('python','torch','transformers')),
            f'native Python/Torch/Transformers version differs from history: {current}')
    diff = package_diff(historical['env_freeze'], current['env_freeze'])
    frozen = json_pin(bundle/'controls/package-freeze.json', 'db633fe98fae2393e53bad5679f98d9b251c7014bfc84e5484b178b236f3b6dc')
    require(frozen['differences'] == diff and frozen['actual_portable'] == current['env_freeze'] and
            frozen['historical_rank8'] == frozen['historical_first_task_rank16'] == historical['env_freeze'],
            'full runtime freeze differs from workstation comparison')
    return {'historical': historical, 'actual': current, 'differences': diff, 'python': str(py),
            'runtime_manifest_sha256': RUNTIME, 'runtime_entries_verified': len(expected)}


def bundle_root(bundle, local):
    bundle = Path(bundle).resolve(strict=True)
    require(bundle == REMOTE/'bundle' if not local else bundle.parts[-4:] == ART.parts + ('bundle',),
            f'unexpected bundle root: {bundle}')
    return bundle


def preclaim(bundle, local=False):
    """Cheap read-open/size gate, not a substitute for resolve's content checks."""
    bundle = bundle_root(bundle, local)
    ready, _ = source_lists(bundle)
    inventory = inputs(bundle, ready, local, hash_content=False)
    payload = bundle.parent.parent/'xattn-o-comp/payload' if local else OLD_PAYLOAD
    py = payload/'python/bin/python3.10'
    require(py.resolve(strict=True) == py and os.access(py, os.R_OK | os.X_OK), f'cannot access native Python: {py}')
    return {'data_files': len(inventory), 'data_bytes': sum(v['bytes'] for v in inventory.values()),
            'python': str(py), 'authenticated': False}


def resolve(bundle, local=False):
    bundle = bundle_root(bundle, local)
    ready, history = static(bundle)
    inventory = inputs(bundle, ready, local)
    runtime = packages(bundle, local, history)
    return dict(source=str(bundle/'source'), tools=str(bundle/'tools'), readiness=str(bundle/'readiness-vqav2.json'),
                readiness_sha256=READY, references_sha256=REF, data={k:v['path'] for k,v in inventory.items()},
                inventory=inventory, packages=runtime)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_subparsers(dest='action', required=True)
    actions.add_parser('prepare', help='assemble compact inputs on the workstation; never contact a cluster')
    check = actions.add_parser('check', help='read and authenticate the entire dataset, model, source, controls and runtime')
    check.add_argument('--bundle', required=True, type=Path)
    check.add_argument('--local', action='store_true', help='use workstation originals instead of original SCLAB3 export locations')
    args = ap.parse_args()
    if args.action == 'prepare':
        from assets_prepare import prepare
        result = prepare()
    else:
        result = resolve(args.bundle, args.local)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
