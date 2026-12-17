"""Read-only input identities shared by the D training and evaluation processes."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from top2_evidence import RULE, RUN_IDS, load, require, sha

W = Path('/scratch2/faransansj/ours-campaign-20261112')
I = Path('/scratch2/faransansj/ours-improvements-20261120/d')
N = Path('/scratch2/faransansj/ours-factorial-20261123/d')
PREREG = '0f2fb4b262577569c5084be658570b83056b4c10021e48e847b2e60bffc0db7e'
AGGREGATE = 'd916fcec01110ecb92b2243423116ef4cad8048b5b634b1a1764d9439c914bd9'


def lines(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def inputs(index):
    require(os.environ['SLURM_JOB_ACCOUNT'] == 'ys_ms' and os.environ['SLURM_JOB_PARTITION'] in ('base_suma_rtx3090', 'dell_rtx3090') and os.environ.get('SLURM_JOB_QOS', 'base_qos') == 'base_qos', 'Unexpected allocation')
    require(os.environ['SLURMD_NODENAME'] not in ('node05', 'node24'), 'Excluded node')
    require(sha(I/'preregistration.json') == PREREG and sha(I/'aggregate.json') == AGGREGATE, 'Historical evidence changed')
    plan = load(I/'preregistration.json'); require(plan['rule'] == RULE and sha(plan['manifest']) == plan['manifest_sha256'], 'Historical plan changed')
    spec = plan['rows'][index]; rid = RUN_IDS[index]
    require(spec['run_id'] == rid == f"D-OURS-{spec['setting']}-s{spec['seed']}", 'Unknown row')
    run = Path(spec['run_dir'])
    for name, digest in spec['files'].items():
        require(sha(run/name) == digest, f'Changed native archive: {run/name}')
    proof = load(run/'provenance.json')
    require(proof['ok'] and proof['manifest_sha256'] == plan['manifest_sha256'] and proof['identity']['python_executable'] == sys.executable, 'Native proof mismatch')
    return spec, run, proof


def authenticate_native(spec, proof):
    from run_sema import readiness, smoke_gate
    from prepare_sema_configs import load_manifest
    plan = load(I/'preregistration.json'); manifest = Path(plan['manifest']); identity = proof['identity']
    args = SimpleNamespace(source=W/'src/sema', repo=W/'repo', work_root=W,
        patch=W/'repo/patches/sema-5a45512/0001-execution.patch', preparation=[Path(p['path']) for p in identity['preparation_reports']])
    actual = readiness(args, spec)
    for key in ('source_revision', 'source_archive_sha256', 'source_files', 'patch_sha256', 'overlay_files', 'dataset', 'model', 'package_versions', 'environment_freeze', 'preparation_reports'):
        require(actual[key] == identity[key], f'Historical readiness identity changed: {key}')
    for key in ('name', 'compute_capability', 'torch_cuda'):
        require(actual['gpu'][key] == identity['gpu'][key], 'GPU identity changed: '+key)
    native = load_manifest(manifest)
    gates = smoke_gate(native, Path(native['runs_root']), actual, manifest.parent)
    require(gates == proof['smoke_gate'], 'Historical smoke proofs changed')
    return gates
