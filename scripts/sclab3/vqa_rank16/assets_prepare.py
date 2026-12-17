"""Workstation-only construction of the compact VQAv2 input package (never stages a job)."""
import gzip
from importlib import metadata
import json
from pathlib import Path
import subprocess

from assets import ART, CAP, EX, INIT, LAUNCH, PROV, READY, REF, RUNTIME, WARM, json_pin, package_diff, read_pin, require, sha


def store(dest, raw, expected):
    require(sha(raw) == expected, f'cannot package {dest}: expected {expected}, found {sha(raw)}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(not dest.is_symlink() and dest.resolve() == dest, f'unsafe output alias: {dest}')
    if dest.exists():
        read_pin(dest, expected)
    else:
        with dest.open('xb') as f:
            f.write(raw)


def prepare():
    repo = Path(__file__).resolve().parents[3]
    bundle = repo/ART/'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    require(bundle.resolve() == bundle, 'bundle is not an ordinary directory')
    sclab = repo/'artifacts/sclab3'
    old = sclab/'xattn-o-comp'
    arch = repo/'artifacts/yonsei-dc1'
    launch = arch/'vqa-rank16-20261201/launch'
    tools = repo/'scripts/yonsei_dc1'
    # The two scratch directories are workstation-retained copies, *not* remote
    # dependencies. Only hash-identical bytes are consumed. Once assembled, the
    # compact bundle is itself a complete source of those immutable preimages.
    prior = Path('/tmp/vqa-warm-validation.zVpsU4xb/ours-campaign-20261112/repo')
    native = Path('/tmp/tmp.RtkyrGrayb/scot')
    source = old/'payload/sources/nextqa'
    origins = {}

    def select(rel, digest, *paths):
        for p in (*paths, bundle/rel):
            if p.is_file():
                raw = p.read_bytes()
                if sha(raw) == digest:
                    store(bundle/rel, raw, digest)
                    origins[str(rel)] = str(p.relative_to(repo)) if p.is_relative_to(repo) else str(p)
                    return
        raise ValueError(f'missing exact preimage {rel}, SHA256 {digest}; searched: {[str(p) for p in paths]}')

    select('controls/launch.sha256', LAUNCH, launch/'launch.sha256')
    for row in (bundle/'controls/launch.sha256').read_text().splitlines():
        digest, rel = row.split('  ')
        select(rel, digest, launch/rel)
    ref = json_pin(bundle/'references.json', REF)
    for rel, digest in ref['sources'].items():
        select('controls/'+rel, digest, repo/rel)
    select('controls/r16-initialization.json', INIT, repo/CAP/'initialization.json')
    select('controls/rank8-provenance.json.gz', PROV, repo/WARM/'runs/A-VQA-STD/provenance.json.gz')
    ready_raw = gzip.decompress((bundle/'controls'/WARM/'readiness-vqav2.json.gz').read_bytes())
    store(bundle/'readiness-vqav2.json', ready_raw, READY)
    ready = json.loads(ready_raw)
    require(ready['files_sha256'] == ref['rank8']['source_files_sha256'], 'native code closure mismatch')
    for key, digest in ready['files_sha256'].items():
        out = 'source/'+key
        candidates = [source/key, prior/key, repo/key,
                      arch/'xattn-o-lr1e3-20261127/base'/key,
                      arch/'first-task-cw-lr-20261126/runtime'/Path(key).name,
                      tools/'ours/a_warm'/Path(key).name, native/key.removeprefix('VL-T5/')]
        if key == 'VL-T5/nextqa/train_tv.sh' and not (bundle/out).exists():
            # The workstation's NExT tree has upstream patch 0006. Undo only this
            # one hunked file on stdout to obtain the exact earlier VQAv2 bytes.
            patch = repo/'patches/scot-99ced52/0006-nextqa-execution.patch'
            patch_raw = read_pin(patch, '198fcaa16d9e29e960049088c0acebf81b4129efe7ad31b1005a7e90776f52bf')
            start = patch_raw.index(f'diff --git a/{key} b/{key}\n'.encode())
            delta = patch_raw[start:].split(b'\ndiff --git ', 1)[0].rstrip(b'\n') + b'\n'
            read_pin(source/key, '69ad14ab09f91246fba3abea6ea94032f09d26a799f0abd2e4174a18e02b5170')
            raw = subprocess.check_output(['patch', '--reverse', '--batch', '--quiet', '--fuzz=0', '--output=-', str(source/key)], input=delta)
            store(bundle/out, raw, digest)
            origins[out] = f'{(source/key).relative_to(repo)} (reverse {(patch.relative_to(repo))}, exact SHA)'
        else:
            select(out, digest, *candidates)
    for key, digest in ref['rank8']['runtime_tools_sha256'].items():
        select('tools/'+key, digest, tools/key, prior/'scripts/yonsei_dc1'/key, old/'payload/scripts/yonsei_dc1'/key)
    for key, digest in ref['rank8']['calibration_code'].items():
        select('calibration-code/'+key, digest, launch/'calibration-code'/key, tools/'ours/topk_calib'/key, tools/'ours/factorial_a'/key)
    for name, digest in EX.items():
        select('controls/'+name+'/export-manifest.json', digest, sclab/name/'export-manifest.json')
    select('controls/runtime-manifest.json', RUNTIME, old/'manifest.json')
    # Record actual installed distributions independently of the freeze included
    # in the older runtime manifest. The real interpreter repeats this at launch.
    pins = json_pin(bundle/'controls/runtime-manifest.json', RUNTIME)['packages']
    actual = sorted(d.metadata['Name']+'=='+d.version for d in metadata.distributions(path=[str(old/'payload/site')]))
    require(actual == sorted(pins), 'workstation portable environment differs from sealed package list')
    h8 = json.loads(gzip.decompress((bundle/'controls/rank8-provenance.json.gz').read_bytes()))['env_freeze']
    h16 = json.loads((bundle/'controls'/CAP/'provenance.json').read_bytes())['env_freeze']
    require(h8 == h16, 'historical rank8 and rank16 environment locks differ')
    report = dict(historical_rank8=h8, historical_first_task_rank16=h16, actual_portable=actual,
                  differences=package_diff(h8, actual), portable_manifest_sha256=RUNTIME)
    data = (json.dumps(report, indent=2)+'\n').encode()
    store(bundle/'controls/package-freeze.json', data, sha(data))
    # The provenance inventory lives outside the remote bundle; it records where
    # each byte came from without leaking workstation lookup paths to the loader.
    inventory = bundle.parent/'asset-origins.json'
    if not inventory.exists():
        with inventory.open('x') as f:
            json.dump(origins, f, indent=2, sort_keys=True)
            f.write('\n')
    return dict(bundle=str(bundle), source_files=len(ready['files_sha256']), native_tools=len(ref['rank8']['runtime_tools_sha256']),
                calibration_tools=len(ref['rank8']['calibration_code']), readiness_sha256=READY,
                packages=report['differences'], dataset_model_entries=46, copied_dataset_or_model_bytes=0)
