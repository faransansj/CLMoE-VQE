"""Validate native full-run evidence against both immutable reference experiments."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import torch
from train import READY, SCRATCH, TASKS
from run_ours_vlt5 import dump, sha256


def load(path):
    return json.loads(path.read_text())


def hash_tensor(value):
    return hashlib.sha256(memoryview(value.detach().contiguous().numpy()).cast('B')).hexdigest()


def equal(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return torch.equal(left, right) if torch.is_tensor(left) else left == right


def main():
    root = Path.cwd().resolve()
    run = root / 'runs/A-NQA-STD'
    old = READY.parent / 'runs/A-NQA-STD'
    prior = SCRATCH / 'first-task-capacity-cw-lr-bOixfvgH/nextqa-r8-2917089'
    assert sha256(READY) == '180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'
    assert sha256(old / 'provenance.json') == 'd5607bf29f6f69b1e786197ec00b9605f1f051967922dd5630a88b15c8f6a645'
    assert sha256(prior / 'provenance.json') == '96e8c9789a6e686843c1cf631b13f752b7e9f9ea905e15cfceb144f88ae1458e'
    assert sha256(prior / 'controls.json') == '303b7aab43eabbf19d8ff1513fe0b8b0be07c5ea0e1f51dec0481bdfcc8cb3e6'
    p, op, cp = [load(d/'provenance.json') for d in (run, old, prior)]
    c, cw, ready = load(run/'controls.json'), load(prior/'controls.json'), load(READY)
    summary = load(root/'summary-A-NQA-STD.json')
    s, = summary['runs']
    assert summary['ok'] and s['ok'] and s['reload_exact'] and s['frozen_experts_unchanged']
    assert s['provenance_sha256'] == sha256(run/'provenance.json') and s['checkpoint_hashes'] == p['checkpoint_writes']
    assert p['ok'] and p['profile'] == s['profile'] == dict(op['profile'], lr=.001) and p['profile']['tasks'] == TASKS
    assert c['selection'] == ready['selection']['train'] and p['loss_calls'] == op['loss_calls']
    for key in ('model_files_sha256','source_files_sha256','source_patches','executable','gpu','env_freeze','python','torch','transformers'):
        assert p[key] == op[key] == cp[key], key
    assert p['runtime_tools_sha256'] == cp['runtime_tools_sha256']
    for key in ('ours/ours_protocol.py','ours/run_ours_vlt5.py','ours/reload_ours_vlt5.py','ours/summarize_ours_vlt5.py','scot_protocol.py'):
        assert p['runtime_tools_sha256'][key] == op['runtime_tools_sha256'][key], key
    for key in ('stored_parameters','trainable_parameters','router_memory_bytes'):
        assert p[key] == op[key]
    for key, output in [('argv',run),('native_train_argv',run/'snap')]:
        a = op[key].copy(); a[a.index('--output')+1] = str(output); a[a.index('--lr')+1] = '0.001'
        assert a == p[key], key
    # Train logs from both jobs retain the native group order and values.
    expression = r'OURS_GROUP_BEGIN task_idx=(\d+) task=(\w+) group=(G\d+) epochs=(\d+) train_questions=(\d+) replay_questions=(\d+) train_batches=(\d+)'
    order = re.findall(expression, (root/f"logs/warmLR-train-{p['slurm_job_id']}.log").read_text())
    original = re.findall(expression,(READY.parent/'logs/wA-train-A-NQA-STD-2831446.log').read_text())
    assert order == original and len(order) == 40
    expected_epochs = [f'{task}:{group}:{epoch}' for _,task,group,*_ in order for epoch in range(3)]
    assert c['ordered_epochs'] == expected_epochs and set(c['epochs']) == set(expected_epochs)
    assert set(c['optimizer_used_lrs']) == {f'{task}:{group}' for _,task,group,*_ in order}
    totals = {t:{'rows_per_epoch':0,'row_exposures':0,'updates':0,'groups':[]} for t in TASKS}
    for idx,task,group,epochs,rows,replay,batches in order:
        rows, batches = int(rows), int(batches)
        assert TASKS[int(idx)] == task and epochs == '3' and replay == '0' and rows == c['selection'][task]['groups'][group]['count']
        assert batches == math.ceil(rows/80)
        for e in range(3):
            rec = c['epochs'][f'{task}:{group}:{e}']
            assert rec['rows'] == rows and rec['batches'] == batches
            if task == 'CW':
                ref = cw['epochs'][f'{group}:{e}']; assert all(ref[k] == v for k,v in rec.items())
        rates = c['optimizer_used_lrs'][f'{task}:{group}']; assert len(rates) == 3*batches
        steps = 3*(rows//80); warm = int(steps*.1)
        for i, used in enumerate(rates):
            mult = i/max(1,warm) if i<warm else max(0,(steps-i)/max(1,steps-warm))
            assert len(used)==2 and all(math.isclose(v,.001*mult,rel_tol=1e-14) for v in used)
        if task == 'CW':
            assert rates == cw['optimizer_schedule'][len(totals[task]['groups'])]['used_lrs']
        rec = totals[task]; rec['rows_per_epoch'] += rows; rec['row_exposures'] += 3*rows; rec['updates'] += len(rates); rec['groups'].append(group)
    assert sum(x['updates'] for x in totals.values()) == p['loss_calls']
    assert sha256(prior/'snap/ours_stage_00_CW.pth') == cp['checkpoint_writes'][0]['sha256']
    reference_stage = torch.load(prior/'snap/ours_stage_00_CW.pth',map_location='cpu')
    prev, proofs, coverage = {}, [], []
    for i,task in enumerate(TASKS):
        state = torch.load(run/f'snap/ours_stage_{i:02}_{task}.pth',map_location='cpu')
        receipt = load(run/f'snap/warm_init_{i:02}.json')
        assert receipt['stage'] == i and receipt['source_stage'] == (i-1 if i else None) and receipt['older_frozen'] and receipt['independent_storage'] is bool(i)
        projections = state['bank']['projections']; assert len(projections)==72 and projections.keys()==receipt['targets'].keys()
        next_hash = {}; changed = 0
        for name, projection in projections.items():
            for factor in ('A','B'):
                trace = receipt['targets'][name][factor]; inherited = prev.get((name,factor))
                assert trace['source'] == inherited and trace['initialized'] == (inherited or trace['allocated'])
                tensor = projection['state'][f'{factor}.{i}']; assert torch.isfinite(tensor).all()
                next_hash[name,factor] = hash_tensor(tensor)
                if factor=='B':
                    assert torch.count_nonzero(tensor); changed += trace['initialized'] != next_hash[name,factor]
        assert changed; prev = next_hash
        proofs.append({'task':task,'source_stage':receipt['source_stage'],'verified_QV_factors':144,'changed_B_after_training':changed})
        if i == 0:
            cw_bank_match = equal(state['bank'], reference_stage['bank'])
            cw_router_match = equal(state['router'], reference_stage['router'])
        result = p['evaluation_rows'][i]['result']; oldrow = op['evaluation_rows'][i]['result']
        qids = result['question_ids']; assert qids == oldrow['question_ids'] == load(run/f'snap/question_ids_stage_{i:02}.json')
        assert list(qids)==TASKS[:i+1] and all(qids[t]==ready['selection']['test'][t]['all']['ids'] for t in qids)
        assert len(result['predictions']) == sum(len(v) for v in qids.values()) and set(result['predictions']) == {v for vs in qids.values() for v in vs}
        coverage.append({t:{'count':len(qids[t]),'ids_sha256':ready['selection']['test'][t]['all']['ids_sha256']} for t in qids})
    for path, digest in p['json_artifacts_sha256'].items(): assert sha256(run/'snap'/path)==digest,path
    v = load(root/'cw-validation/validation.json'); assert v['checkpoint_sha256']==p['checkpoint_writes'][0]['sha256']
    test = s['matrices']['test']['all']; acquisition = {t:test[t][t] for t in TASKS}
    out = dict(job=os.environ['SLURM_JOB_ID'],ok=True,train_job=p['slurm_job_id'],readiness_sha256=sha256(READY),
               training_provenance_sha256=sha256(run/'provenance.json'),strict_summary_sha256=sha256(root/'summary-A-NQA-STD.json'),
               warm_reference_job=op['slurm_job_id'],warm_reference_provenance_sha256=sha256(old/'provenance.json'),
               cw_reference_job=cp['slurm_job_id'],cw_reference_provenance_sha256=sha256(prior/'provenance.json'),
               full_group_order_matches_primary=True,full_native_argv_except_lr_and_output_matches_primary=True,
               train=totals,bf16_finite_forwards=p['loss_calls'],actual_lrs_verified_both_groups=True,
               stage_zero_bank_bitwise_equal_to_cw_reference=cw_bank_match,stage_zero_router_equal_to_cw_reference=cw_router_match,
               cw_ordered_batches_targets_and_rates_match_reference=True,cw_validation_score=v['score'],cw_validation_exact=v['exact'],
               warm_copies=proofs,ordered_test_coverage=coverage,metrics=s['metrics']['test']['all'],acquisition=acquisition,
               mean_acquisition=sum(acquisition.values())/len(acquisition),controls_sha256=sha256(run/'controls.json'),
               validation_sha256=sha256(root/'cw-validation/validation.json'))
    dump(root/'native-certificate.json',out)
    print('NATIVE_CERTIFIED',out['metrics'], flush=True)


if __name__ == '__main__':
    main()
