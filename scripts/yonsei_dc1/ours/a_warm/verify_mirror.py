"""Run unmodified native validate_run on a read-only original-path mount, never as a Slurm job."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys

BASE = Path('/scratch2/faransansj')
A = BASE / 'ours-improvements-20261120/a'
O = BASE / 'ours-campaign-20261112'
TOOLS = O / 'repo/scripts/yonsei_dc1/ours'
sys.path[:0] = [str(TOOLS), str(A / 'package')]
from ours_protocol import require, sha256
from previous_qv import tensor_digest
from scot_protocol import ids_digest
from summarize_ours_vlt5 import validate_run
import torch


def load(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name'); parser.add_argument('original'); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require('SLURM_JOB_ID' not in os.environ and torch.__version__ == '2.2.2+cpu', 'Expected independent pinned CPU workstation runtime')
    run = A / 'runs' / args.name; reload = run.with_name(run.name + '-reload') / 'reload.json'
    cp = load(run / 'provenance.json')
    native = TOOLS / 'summarize_ours_vlt5.py'
    require(sha256(native) == cp['runtime_tools_sha256']['ours/summarize_ours_vlt5.py'], 'Native verifier differs from recorded runtime')
    preparation = load(A / 'preparation.json')
    require(sha256(A / 'package/previous_qv.py') == preparation['package_sha256']['previous_qv.py'], 'Warm helper differs')
    result = validate_run(run, reload)
    original = O / 'a' / args.original
    require(sha256(original) == sha256(A / 'expected' / args.original), 'Original summary differs')
    old, = load(original)['runs']; config = result['profile']; tasks = config['tasks']
    require(config == old['profile'] and old['ok'] and old['frozen_experts_unchanged'] and old['reload_exact'], 'Baseline profile differs')
    prior = Path(old['run']); require(prior.name == run.name, 'Wrong baseline')
    require(sha256(prior / 'provenance.json') == old['provenance_sha256'], 'Original provenance differs')
    op = load(prior / 'provenance.json'); flags = op['native_train_argv'].copy(); flags[flags.index('--output')+1] = str(run / 'snap')
    require(cp['native_train_argv'] == flags, 'Training arguments differ')
    ready = A / ('readiness-' + config['dataset'] + '.json')
    require(sha256(ready) == preparation['datasets'][config['dataset']]['new_sha256'] and cp['source_files_sha256'] == load(ready)['files_sha256'] and cp['model_files_sha256'] == op['model_files_sha256'], 'Readiness mismatches')
    proofs, coverage, previous = [], [], {}
    for idx, task in enumerate(tasks):
        proof = run / 'snap' / f'warm_init_{idx:02d}.json'; observed = load(proof); entries = observed['targets']
        require(sha256(proof) == cp['json_artifacts_sha256'][proof.name] and observed['stage'] == idx and observed['source_stage'] == (idx-1 if idx else None) and observed['older_frozen'] is True and observed['independent_storage'] is bool(idx), 'Initialization proof differs')
        weights = torch.load(run / 'snap' / f'ours_stage_{idx:02d}_{task}.pth', map_location='cpu')['bank']['projections']
        require(len(weights) == 72 and set(entries) == set(weights), 'Missing Q/V target')
        learned = 0
        for name, proj in weights.items():
            require(set(entries[name]) == {'A', 'B'}, 'Missing factor')
            for factor in ('A', 'B'):
                info = entries[name][factor]; prior_hash = previous.get((name, factor))
                require(info['source'] == prior_hash and info['initialized'] == (prior_hash or info['allocated']), 'Incorrect source/initialized factor')
                weight = proj['state'][f'{factor}.{idx}']; require(torch.isfinite(weight).all(), 'Nonfinite trained factor')
                if factor == 'B':
                    require(torch.count_nonzero(weight).item() > 0, 'Unlearned zero B tensor')
                previous[name, factor] = tensor_digest(weight)
                learned += factor == 'B' and previous[name, factor] != info['initialized']
        require(learned > 0, 'No learning at this stage')
        proofs.append({'stage': idx, 'proof_sha256': sha256(proof), 'learned_B_tensors_changed': learned, 'initialized_factors': 144})
        for split in result['matrices']:
            def qids(p):
                r, = [v['result'] for v in p['evaluation_rows'] if v['args']==[idx] and v['result']['split']==split]; return r['question_ids']
            ids = qids(cp); require(list(ids) == tasks[:idx+1] and ids == qids(op), 'Ordered coverage mismatch')
            coverage.append({'stage':idx, 'split':split, 'tasks':{k:{'count':len(v),'ids_sha256':ids_digest(v)} for k,v in ids.items()}})
    report = {'ok': True, 'authority': 'independent-workstation-verification; not Slurm collector', 'host':socket.gethostname(), 'slurm_job':None, 'torch':str(torch.__version__), 'native_verifier_sha256':sha256(native), 'local_verifier_sha256':sha256(Path(__file__)), 'runs':[result], 'pairing':{'baseline_summary_sha256':sha256(original), 'reload_sha256':sha256(reload), 'stage_proofs':proofs, 'ordered_coverage':coverage}}
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False); handle.write('\n')
    print('INDEPENDENT_WORKSTATION_PASS', args.name, flush=True)


if __name__=='__main__':
    main()
