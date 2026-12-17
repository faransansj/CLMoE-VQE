#!/usr/bin/env python3
"""Prepare a new BUNDLE/ready as the administrator. Never operate on the original assets in place."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace

CODE_SOURCE = Path('/data/midori/runs/scot-dual-amp-smoke-20261102-183711-dflye373/public/code')
MODEL_SOURCE = Path('/data/midori/runs/s13c-scot-prepare-20261030-091734-xngw5c4d/shared/models/t5-base')
INPUT_SOURCE = Path('/data/midori/nextqa-inputs-ykIgNh')


def copy_new(source, target, *, expected_size=None):
    """Read from opened directories, not a re-resolved shared pathname. Never follow links."""
    if not source.is_absolute() or '..' in source.parts:
        raise ValueError(f'Expected an absolute asset path without traversal: {source}')
    dflags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open('/', dflags)
        stack.callback(os.close, parent)
        for part in source.parts[1:-1]:
            parent = os.open(part, dflags, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        reader = stack.enter_context(os.fdopen(fd, 'rb'))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid not in (0, os.getuid()):
            raise ValueError(f'Expected a regular administrator-owned input: {source}')
        if st.st_size > 2 * 1024**3 or (expected_size is not None and st.st_size != expected_size):
            raise ValueError(f'Unexpected input size: {source}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as writer:
            remaining = st.st_size
            while remaining:
                chunk = reader.read(min(4 * 1024**2, remaining))
                if not chunk:
                    raise ValueError(f'Input shortened while copying: {source}')
                writer.write(chunk)
                remaining -= len(chunk)
            if reader.read(1):
                raise ValueError(f'Input grew while copying: {source}')


def prepare(staging, bundle, source, model, inputs):
    staging = staging.resolve(strict=True)
    bundle = bundle.resolve(strict=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(staging / 'tools')]
    from diagnose_scot_predictions import require, sha256
    from native_assets import (CODE, DATASETS, MODEL, PATCH, RAW, RESOURCES, check_files,
                               evidence, projection)
    from prepare_scot_protocol_assets import (extract_one, literal, prepare_nextqa, selection,
                                              verify_nextqa_features)
    from run_scot_initialization_control import save_json
    from importlib.metadata import version

    require(os.geteuid() != 0 and bundle.stat().st_uid == os.geteuid(), 'Run as the unprivileged bundle owner')
    require(not staging.is_relative_to(bundle) and not bundle.is_relative_to(staging), 'Staging overlaps bundle')
    ready = bundle / 'ready'
    ready.mkdir()  # exclusive, including after an interrupted or failed preparation
    reference, manifest = evidence(staging)
    plan = projection(reference, manifest)
    require({k: version(k) for k in plan['nextqa_packages']} == plan['nextqa_packages'],
            'Install the pinned NextQA dependencies into the private environment before preparation')
    for name in ('manifest.json', 'reference.json', PATCH):
        copy_new(staging / name, ready / name)
    # Authenticate the copies before using the patch, archive members, or staged metadata.
    evidence(ready)
    require(sha256(ready / PATCH) == plan['sources']['public']['patches'][0]['sha256'], 'Patch SHA256 mismatch')
    code = ready / CODE
    for name, expected in manifest['source_files_sha256'].items():
        target = code / name
        copy_new(source / name, target)
        require(sha256(target) == expected, f'Original public source differs: {name}')
    subprocess.run(['git', 'apply', '--no-index', str(ready / PATCH)], cwd=code, check=True)
    for name, expected in plan['sources']['public']['files_sha256'].items():
        require(sha256(code / name) == expected, f'Patched public source differs: {name}')
    for name, expected in plan['model_files_sha256'].items():
        target = ready / MODEL / name
        copy_new(model / name, target)
        require(sha256(target) == expected, f'Historical T5-base asset differs: {name}')

    # Accept exactly the filenames from the user's authenticated SCLAB3 transfer.
    for relative, expected in plan['inputs'].items():
        if Path(relative).parent != RAW:
            continue
        name = Path(relative).name
        uploaded = inputs / ('vid_feat.zip' if name == 'vid_feat-user-bac0caf8.zip' else name)
        copy_new(uploaded, ready / relative, expected_size=expected['size'])
        require(sha256(ready / relative) == expected['sha256'], f'Uploaded input differs: {uploaded}')
    raw = ready / RAW
    options = SimpleNamespace(nextqa_assets=raw, feature_archive=[raw / 'vid_feat-user-bac0caf8.zip'],
                              feature_file=[raw / 'app_mot_test.h5'])
    tasks = literal(code / 'Question_type_nextqa.py', 'All_Q')
    groups = literal(code / 'Question_type_nextqa.py', 'All_V')
    require(tasks == plan['tasks'] and list(groups.items()) == list(plan['groups'].items()),
            'Native question types or category splits differ')
    datasets = ready / DATASETS
    prepare_nextqa(options, datasets, tasks, {})
    archive = code / 'VL-T5/nextqa/nltk_data/tokenizers/punkt_tab.zip'
    for relative in plan['inputs']:
        if Path(relative).is_relative_to(RESOURCES):
            extract_one(archive, 'punkt_tab/english/' + Path(relative).name, ready / relative)

    check_files(ready, plan, published=False)
    selections, videos = selection(datasets, 'nextqa', tasks, groups)
    require(selections == plan['selection'], 'Native train/val/test ordered selections differ from reference')
    require(verify_nextqa_features(datasets, videos) == plan['features'], 'Native feature coverage differs')
    tools = bundle / 'tools'
    require(tools.is_dir() and not tools.is_symlink(), 'Install the native protocol runners in BUNDLE/tools first')
    for name in ('host_runtime.py', 'native_assets.py'):
        copy_new(Path(__file__).with_name(name), tools / name)
    save_json(ready / 'readiness.json', plan)  # final success marker; never publish on a failed check
    print(f'Authenticated public NextQA runtime: {ready / "readiness.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staging', type=Path)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    prepare(args.staging, args.bundle, CODE_SOURCE, MODEL_SOURCE, INPUT_SOURCE)


if __name__ == '__main__':
    main()
