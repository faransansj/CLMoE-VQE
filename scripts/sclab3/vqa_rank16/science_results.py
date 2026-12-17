"""Certify the full native stream before publishing either comparison."""
import math
import random
import re

from science_controls import RANK8, digest, router_proof, tensor_bytes
from science_runtime import NAME, emit, get, require, sha

FIELDS = ('AP', 'acquisition', 'Forget', 'BWT')
LIMIT = ('One full native seed. The historical warm rank-8 and single-task rank-16 controls ran on RTX 3090; '
         'the new run uses L40S. Deltas are observed protocol-matched comparisons, not a rank-only causal effect.')


def difference(a,b):
    require(a.keys() == b.keys(), 'Incompatible comparison fields')
    return {k:a[k]-b[k] for k in a}


def epoch_control(rt, prov, run):
    control = get(run/'controls.json')
    wanted = [(i, split) for i in range(10) for split in ('test','val')]
    assert [(r['stage'],r['split']) for r in control['routing']] == wanted
    assert control['epochs'] == 150
    pattern = re.compile(r'OURS_GROUP_BEGIN task_idx=(\d+) task=(\w+) group=(G\d+) epochs=(\d+) train_questions=(\d+) replay_questions=(\d+) train_batches=(\d+)')
    records = pattern.findall((rt.root/'logs/train.log').read_text(errors='replace'))
    # Reconstruct the authenticated native random_dic, without modifying its RNG.
    # Historical per-batch target hashes are available for stage 0, not stages 1–9.
    rng = random.Random(rt.old['profile']['seed'])
    expected, updates, batches = [], 0, 0
    first = rt.ref['first_task']['epochs']
    first_updates = {}
    epoch_files = []
    for i,task in enumerate(rt.tasks):
        path = run/f'epochs-{i:02d}.json'
        epochs = get(path); epoch_files.append(sha(path))
        groups = list(rt.ready['groups']); rng.shuffle(groups)
        assert list(epochs) == [f'{g}:{epoch}' for g in groups for epoch in range(3)]
        for g in groups:
            n = rt.ready['selection']['train'][task]['groups'][g]['count']
            nb = math.ceil(n/80)
            expected.append(tuple(map(str, (i,task,g,3,n,0,nb))))
            for e in range(3):
                k = f'{g}:{e}'; r = epochs[k]
                assert (r['rows'], r['batches']) == (n, nb) and 0 < r['updates'] <= nb
                for h in ('ordered_batches_sha256', 'sampled_targets_sha256'):
                    assert re.fullmatch(r'[0-9a-f]{64}', r[h]) and r[h] != 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
                updates += r['updates']; batches += nb
                if not i:
                    assert all(r[field] == first[k][field] for field in r if field != 'updates')
                    first_updates[k] = dict(actual=r['updates'], archived=first[k]['updates'])
    assert len(records) == 50 and records == expected
    assert control['group_order'] == [[r[1],r[2]] for r in records]
    assert batches == prov['loss_calls'] == rt.old['loss_calls'] == 20235
    assert get(rt.root/'first-optimizer-step.json')['optimizer_step_confirmed']
    return dict(schedule=records, group_order_source='Reconstructed pinned native random_dic, seed 66666; not a copied historical group log.',
                epochs=150, epoch_files_sha256=epoch_files, loss_calls=batches, optimizer_updates=updates,
                first_task_updates=first_updates, noninitial_sampled_targets='Recorded per group/epoch; historical digests unavailable.',
                routing_histograms=control['routing'])


def stage_control(rt, run, src):
    import torch
    from contract import bank_tensors
    first = rt.ref['first_task']; previous = {}
    checks, initial = [], None
    old_stages = get(rt.bundle/'rank8-bank.json')['stages']
    for i,task in enumerate(rt.tasks):
        path = run/'snap'/f'ours_stage_{i:02d}_{task}.pth'
        state = torch.load(path,map_location='cpu')
        meta, bank, router = state['meta'], state['bank'], state['router']
        ids = meta['router_question_ids']
        assert meta == dict(task_list=rt.tasks,idx=i,mode='expand',rank=16,alpha=32,feature_dim=2816,router_memory=500,seed=66666,router_question_ids=ids)
        assert list(ids) == rt.tasks[:i+1] and all(len(v) == len(set(v)) == 500 for v in ids.values())
        ids_sha, router_sha = router_proof(state)
        assert ids_sha == RANK8[i][0], f'Stage {i} router training IDs differ from certified warm rank-8 checkpoint'
        memory = router['memory']
        assert {k:v for k,v in router.items() if k != 'memory'} == dict(feature_dim=2816,memory_per_task=500,ridge=1.,modality='joint',
               modality_slices={'image':(0,2048),'question':(2048,2816)},seed=66666,num_experts=i+1,per_task_limit=None)
        assert len(memory) == i+1 and all(j == label and features.shape == (500,2816) and torch.isfinite(features).all() for j,(features,label) in enumerate(memory))
        warm_path = run/'snap'/f'warm_init_{i:02d}.json'; warm = get(warm_path)
        assert warm['stage'] == i and warm['source_stage'] == (i-1 if i else None) and warm['older_frozen'] and warm['independent_storage'] == bool(i)
        assert set(warm['targets']) == set(bank['projections']) and len(warm['targets']) == 72
        learned, changed = {}, 0
        for name,proof in warm['targets'].items():
            p = bank['projections'][name]
            assert name.endswith(('.q','.v')) and (p['rank'],p['alpha']) == (16,32) and set(proof) == {'A','B'}
            assert set(p['state']) == {f'{factor}.{s}' for factor in ('A','B') for s in range(i+1)}
            for factor,a in proof.items():
                expected = previous[(name,factor)] if i else None
                assert a['source'] == expected and a['initialized'] == (expected if i else a['allocated'])
                tensor = p['state'][f'{factor}.{i}']
                assert tensor.ndim == 2 and tensor.shape[0 if factor == 'A' else 1] == 16 and torch.isfinite(tensor).all()
                learned[(name,factor)] = tensor_bytes(tensor)
            changed += learned[(name,'B')] != proof['B']['initialized']
        assert changed == 72, 'A Q/V update is missing from the stage checkpoint'
        previous = learned
        old = old_stages[i]
        assert (old['stage'],old['task']) == (i,task)
        checks.append(dict(stage=i,task=task,rank8_checkpoint_sha256=old['checkpoint_sha256'],ordered_training_ids_equal=True,
                           router_ids_sha256=ids_sha,router_sha256=router_sha,rank8_router_sha256=RANK8[i][1],
                           router_state_equal_3090=router_sha == RANK8[i][1],warm_proof_sha256=sha(warm_path),learned_B_tensors_changed=changed))
        if not i:
            current = bank_tensors(state)
            historical = first['learned_tensors']
            assert current.keys() == historical.keys() and all(v[:2] == historical[k][:2] for k,v in current.items())
            initial = dict(learned_tensors_equal=current == historical,matching_tensors=sum(v==historical[k] for k,v in current.items()),
                           total_tensors=len(current),learned_tensor_digests=current,router_training_ids_equal=ids_sha==first['router_training_ids'])
        if i == 9:
            final = torch.load(run/'snap/ours_final.pth', map_location='cpu')
            assert final['meta'] == meta and router_proof(final) == (ids_sha,router_sha)
    return checks, initial


def primary(rt):
    root = rt.root; run = root/'runs'/NAME; summary_path = root/f'summary-{NAME}.json'
    summary = get(summary_path); src, = summary['runs']; provpath = run/'provenance.json'; prov = get(provpath)
    reloadpath = root/'runs'/f'{NAME}-reload'/'reload.json'; reload = get(reloadpath)
    assert summary['ok'] and src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged'] and not src['diagnostic_only']
    assert reload['training_provenance_sha256'] == src['provenance_sha256'] == sha(provpath)
    assert prov['ok'] and prov['status'] == 'completed' and reload['ok'] and reload['exact']
    assert prov['execution']['pid'] != reload['execution']['pid'] and prov['execution']['cuda_visible_devices'] == reload['execution']['cuda_visible_devices']
    assert prov['gpu'] == reload['gpu'] == 'NVIDIA L40S' and prov['profile'] == src['profile'] == dict(rt.old['profile'],rank=16,alpha=32)
    assert (prov['trainable_parameters'], prov['stored_parameters']) == (3350784,33507840)
    assets = get(root/'assets-bound.json')
    for p in (prov,reload):
        assert p['source_files_sha256'] == rt.old['source_files_sha256'] and p['model_files_sha256'] == rt.old['model_files_sha256']
        assert p['runtime_tools_sha256'] == rt.old['runtime_tools_sha256']
        for k in ('python','torch','transformers','env_freeze'):
            assert p[k] == assets['packages']['actual'][k], 'Worker package provenance differs: ' + k
    control = epoch_control(rt,prov,run)
    router,initial = stage_control(rt,run,src)
    fv = get(run/'first-validation.json'); init = get(run/'initialization.json')
    assert fv['questions'] == rt.ref['first_task']['validation_questions']['count'] and fv['equals_3090']['question_ids']
    initial.update(validation=fv,archived_3090_first_validation_score=33.14,initialization_equal_3090=init['equals_3090'],
                   initialization_sha256=sha(run/'initialization.json'))
    matrix = src['matrices']['test']['all']; diagonal = {t:matrix[t][t] for t in rt.tasks}
    metrics = {k:src['metrics']['test']['all'][k] for k in ('AP','Forget','BWT')}; metrics['acquisition'] = sum(diagonal.values())/len(rt.tasks)
    emit(root/'primary.json', dict(complete=True,profile=src['profile'],hardware=prov['gpu'],historical_hardware=rt.old['gpu'],interpretation=LIMIT,
         execution=prov['execution'],strict_summary_sha256=sha(summary_path),reload_sha256=sha(reloadpath),assets_sha256=sha(root/'assets-bound.json'),
         hard=metrics,diagonal=diagonal,diagonal_minus_rank8=difference(diagonal,rt.old['diagonal']),first_task=initial,
         rank8=rt.old['metrics']['hard'],minus_rank8=difference(metrics,rt.old['metrics']['hard']),minus_ER=difference(metrics,rt.ref['ER']),
         routing_training=router,checkpoint_hashes=src['checkpoint_hashes'],**control))


def secondary(rt):
    root = rt.root; primary_path=root/'primary.json'; prim=get(primary_path)
    calpath = root/'calibration/calibrated.json'; cal = get(calpath); selpath=root/'calibration/validation-selection.json'; sel=get(selpath)
    assert prim['complete'] and cal['complete'] and cal['provenance_sha256'] == sha(root/'runs'/NAME/'provenance.json')
    assert sha(selpath) == cal['validation_selection_sha256'] and sel['chosen'] == cal['chosen']
    from calibrate import RULES
    assert len(RULES) == len(sel['grid']) == 85 and [(r['rule'], r['g'],r['lam'],r['tau']) for r in sel['grid']] == RULES
    assert sel['decisions_sha256'] == sha(root/'calibration/val-decisions.jsonl.gz')
    assert sel['questions'] == sum(rt.ready['selection']['val'][t]['all']['count'] for t in rt.tasks)
    assert len(cal['stages']) == len(rt.tasks) and list(cal['matrix']) == rt.tasks
    for i,stage in enumerate(cal['stages']):
        ts = rt.tasks[:i+1]; t = rt.tasks[i]
        assert (stage['stage'],stage['task']) == (i,t) and stage['hard_answer_order_and_routing_parity']
        assert set(stage['routing']) == set(cal['matrix'][t]) == set(ts)
        assert stage['decisions_sha256'] == sha(root/'calibration'/f'test-decisions-{i:02}.jsonl.gz')
        for task,row in stage['routing'].items():
            n=rt.ready['selection']['test'][task]['all']['count']
            assert sum(row['selected'].values()) == row['n'] == n and 0 <= row['switched'] <= row['second_evaluated'] <= n
            assert all(0 <= int(e) <= i for e in row['selected'])
    m = {k:cal['metrics'][k] for k in FIELDS}
    emit(root/'comparison.json',dict(complete=True,units='VQA percentage points; one native seed', interpretation=LIMIT,
         hardware=prim['hardware'],historical_hardware=prim['historical_hardware'],profile=prim['profile'],
         primary=prim['hard'],rank8_hard=prim['rank8'],primary_minus_rank8=prim['minus_rank8'],primary_minus_ER=prim['minus_ER'],
         rank16_calibrated=m,rule=cal['chosen'],rank8_calibrated=rt.old['metrics']['cal'],rank8_rule=rt.old['chosen'],ER=rt.ref['ER'],
         calibrated_minus_rank8=difference(m,rt.old['metrics']['cal']),calibrated_minus_ER=difference(m,rt.ref['ER']),
         calibrated_minus_own_hard=difference(m,prim['hard']),primary_sha256=sha(primary_path),calibrated_sha256=sha(calpath)))
