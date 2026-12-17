"""Project the pinned DC1 public NextQA evidence onto an entirely physical, relative tree."""
import os
from pathlib import Path
import stat

from diagnose_scot_predictions import load_json, require, sha256
from run_scot_initialization_control import ENVIRONMENT

REFERENCE_SHA256 = 'fe88b978193e6e9a01320c58d62e7f6e842eb1c19221f388771ba2cc0c553ed4'
MANIFEST_SHA256 = '17ed26bc88c1f83335f431b5fa75a01e49c085c191dfa0e40033c0c51aee2511'
PATCH = '0006-nextqa-execution.patch'
CODE = Path('sources/public')
MODEL = CODE / 'models/t5-base'
DATASETS = CODE / 'datasets'
RESOURCES = Path('nltk_data')
RAW = Path('archives')
FOLDS = ('G0', 'G1', 'G2', 'G3', 'G4')


def evidence(root):
    for name, expected in [('reference.json', REFERENCE_SHA256), ('manifest.json', MANIFEST_SHA256)]:
        path = root / name
        require(path.is_file() and not path.is_symlink() and sha256(path) == expected,
                f'Missing or incorrect pinned evidence: {name}')
    return load_json(root / 'reference.json'), load_json(root / 'manifest.json')


def input_paths(reference):
    old_datasets = Path(reference['datasets'])
    old_nltk = Path(reference['nltk_data'])
    result = {}
    for original, item in reference['inputs'].items():
        path = Path(original)
        if path.is_relative_to(old_datasets):
            relative = DATASETS / path.relative_to(old_datasets)
        elif path.is_relative_to(old_nltk):
            relative = RESOURCES / path.relative_to(old_nltk)
        else:
            relative = RAW / path.name
        result[str(relative)] = {'size': item['size'], 'sha256': item['sha256']}
    return result


def projection(reference, manifest):
    public = reference['sources']['public']
    require(reference['dataset'] == 'nextqa' and reference['ok'] and list(reference['groups']) == list(FOLDS),
            'Unexpected reference profile')
    require(manifest['variant'] == 'public' and set(manifest['source_files_sha256']) == set(public['files_sha256'])
            and manifest['model']['files_sha256'] == reference['model_files_sha256'], 'Public evidence mismatch')
    return {
        'kind': 'SCoT-SCLAB3-public-nextqa-readiness', 'ok': True, 'reference_sha256': REFERENCE_SHA256,
        'original_readiness_sha256': reference['original_readiness_sha256'], 'public_manifest': 'manifest.json',
        'manifest_sha256': MANIFEST_SHA256, 'revision': manifest['revision'],
        'datasets': str(DATASETS), 'model': str(MODEL), 'nltk_data': str(RESOURCES),
        'sources': {'public': {'code': str(CODE), 'files_sha256': public['files_sha256'],
                               'patches': [{'path': PATCH, 'sha256': public['patches'][0]['sha256']}]}},
        'inputs': input_paths(reference),
        'environment': {key: manifest['environment'][key] for key in ENVIRONMENT},
        **{key: reference[key] for key in ('dataset', 'tasks', 'groups', 'model_files_sha256', 'nextqa_packages',
                                          'selection', 'features', 'annotation_revision')},
    }


def check_files(root, ready, *, published):
    """No unknown modules, links to host assets, devices, or unhashed HDF5 files."""
    source = ready['sources']['public']
    expected = {CODE / name: digest for name, digest in source['files_sha256'].items()}
    expected.update({MODEL / name: digest for name, digest in ready['model_files_sha256'].items()})
    expected.update({Path(name): item['sha256'] for name, item in ready['inputs'].items()})
    expected[Path(PATCH)] = source['patches'][0]['sha256']
    # evidence() already verified these; the caller compares the readiness to the pinned projection.
    expected.update({Path('reference.json'): None, Path('manifest.json'): None})
    if published:
        expected[Path('readiness.json')] = None
    dirs = {parent for path in expected for parent in path.parents}
    found = set()
    require(root.is_dir() and not root.is_symlink(), 'Ready root must be a physical directory')
    def onerror(error):
        raise error
    for directory, children, files in os.walk(root, onerror=onerror, followlinks=False):
        directory = Path(directory)
        for name in children:
            path = directory / name
            require(path.relative_to(root) in dirs and not path.is_symlink(), f'Unexpected directory: {path}')
        for name in files:
            path = directory / name
            relative = path.relative_to(root)
            st = path.lstat()
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and relative in expected,
                    f'Unexpected or linked file: {path}')
            digest = expected[relative]
            if digest is not None:
                require(sha256(path) == digest, f'Content does not match pinned public reference: {relative}')
            item = ready['inputs'].get(str(relative))
            require(item is None or st.st_size == item['size'], f'Input size changed: {relative}')
            found.add(relative)
    require(found == set(expected), f'Missing authenticated files: {sorted(set(expected)-found)}')


def read_paths(path, variant, *, verify_files):
    """Only the pinned projection supplies paths. Never follow paths from the local JSON."""
    require(variant == 'public' and path.name == 'readiness.json' and not path.is_symlink(), 'Wrong readiness')
    root = path.parent
    ready = projection(*evidence(root))
    require(load_json(path) == ready, 'Local readiness differs from pinned public reference')
    if verify_files:
        check_files(root, ready, published=True)
    for key in ('model', 'datasets', 'nltk_data', 'public_manifest'):
        ready[key] = str(root / ready[key])
    ready['inputs'] = {str(root / name): item for name, item in ready['inputs'].items()}
    source = ready['sources']['public']
    source['code'] = str(root / source['code'])
    for patch in source['patches']:
        patch['path'] = str(root / patch['path'])
    return ready
