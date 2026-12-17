"""Live data gates for the frozen C campaign; candidate() is login-node safe."""
import ast
import errno
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import stat


_AUDIT = 'image-audit-2767162.json'
_AUDIT_SHA256 = 'cf0de8de778a1796c0f247dffd36556a70acf7e685c9920da5b105a2d474623d'
_NEW_DATASETS = frozenset(('ImageNet', 'Places365', 'OCRVQA'))


@lru_cache(maxsize=16)
def _sentinels(reason):
    # assets_gate records representative *required files*, not just directories.
    # Derive these from the pinned campaign itself (in particular 5 vs 10 shot).
    _, marker, examples = reason.partition(' missing images; first=')
    if not marker:
        return ()  # No known negative shortcut; defer to the native CPU gate.
    refs = ast.literal_eval(examples)
    if not isinstance(refs, list) or not refs:
        raise ValueError('invalid frozen missing-image evidence: ' + reason)
    for ref in refs:
        path = Path(ref)
        if not path.parts or path.is_absolute() or '..' in path.parts:
            raise ValueError('invalid frozen image path: ' + ref)
    return tuple(dict.fromkeys(refs))


def candidate(work, job):
    """Cheap negative filter for one original campaign job, never an admission."""
    root = Path(work) / 'data/llava'
    for asset in job['required_assets']:
        if asset['ok']:
            continue
        for ref in _sentinels(asset['reason']):
            try:
                info = (root / ref).stat()  # follow approved dataset symlinks
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    return False
                raise
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                return False
    return True


def _requirements(native, job):
    # Same operation-local order as prepare_c_configs.add(); dataset lists and
    # split selection belong to c_protocol, not the admission controller.
    kind, stage, shot = job['kind'], job['stage'], job['shot']
    if kind == 'train':
        yield ('Places365' if shot else native.TASKS[stage - 1], True, shot)
        evaluation = ('Places365',) if shot else native.TASKS[:stage]
    else:
        evaluation = {'zero-shot': native.ZERO_SHOT, 'ablation': native.TASKS,
                      'routing': native.DATASETS, 'qualitative': ('ScienceQA', 'Flickr30k')}[kind]
    for name in evaluation:
        yield name, False, None


def _memoized_gate(check):
    # Cache both success and failure for one CPU pass. Don't retain exceptions
    # (native tracebacks can keep the whole parsed annotation in memory).
    @lru_cache(maxsize=None)
    def result(*args):
        try:
            return check(*args), None
        except (ValueError, OSError, KeyError) as exc:
            return None, str(exc)

    def verify(*args):
        evidence, error = result(*args)
        if error is not None:
            raise ValueError(error)
        return evidence

    return verify


def validator(work):
    """Create verify(job) -> None; missing/invalid inputs raise. One CPU pass only."""
    import c_protocol as native
    from PIL import Image

    work = Path(work)
    payload = (work / _AUDIT).read_bytes()
    if hashlib.sha256(payload).hexdigest() != _AUDIT_SHA256:
        raise ValueError('changed original C annotation audit: ' + _AUDIT)
    pins = {(row['mode'], row['dataset'], row['split']): row['sha256']
            for row in json.loads(payload)['files']}
    image_root = work / 'data/llava'
    decoded = set()

    @_memoized_gate
    def assets(mode, dataset, train, shot):
        evidence = native.assets_gate(work, mode, dataset, train, shot)
        path = native.annotation(work, mode, dataset, train, shot)
        if evidence['annotation']['sha256'] != pins[path.parent.parent.name, dataset, path.stem]:
            raise ValueError('changed original annotation: ' + str(path))
        if dataset in _NEW_DATASETS:
            # Native coverage checks is_file() on *every* row. Newly supplied
            # files must also be readable images, not e.g. an HTML download.
            for row in native.load(path):
                ref = row['image']
                if ref not in decoded:
                    try:
                        with Image.open(image_root / ref) as image:
                            image.load()
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                        raise ValueError(f'invalid native image {ref}: {exc}') from exc
                    decoded.add(ref)
        return evidence

    @_memoized_gate
    def embedding(mode):
        return native.embedding_gate(work, mode)

    def verify(job):
        mode = job['instruction_mode']
        required = list(_requirements(native, job))
        originals = job['required_assets']
        if len(originals) != len(required) + (job['method'] == 'smolora'):
            raise ValueError('asset requirements disagree with frozen campaign: ' + job['id'])
        for requirement, original in zip(required, originals):
            current = assets(mode, *requirement)
            if original['ok']:
                # Paths may be legitimate new symlink targets. The previously
                # certified scorer references and annotation must still match.
                old = original['evidence']
                if (old['annotation']['sha256'] != current['annotation']['sha256'] or
                    [r['sha256'] for r in old['scorer_metadata']] !=
                    [r['sha256'] for r in current['scorer_metadata']]):
                    raise ValueError('changed original scorer/annotation: ' + str(requirement))
        if job['method'] == 'smolora':
            current = embedding(mode)
            original = originals[-1]
            if original['ok'] and any(current[k]['sha256'] != original['evidence'][k]['sha256']
                                      for k in ('tensor', 'provenance', 'source')):
                raise ValueError('changed original ' + mode + ' instruction embeddings')

    return verify
