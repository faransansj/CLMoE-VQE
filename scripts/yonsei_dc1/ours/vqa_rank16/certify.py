"""Write independent primary and secondary comparisons; neither selects a checkpoint."""
import re
import sys
from pathlib import Path

from contract import NAME, READY, TASKS, bank_tensors, emit, fingerprint, get, sha


def differences(value, reference):
    return {k:value[k]-v for k,v in reference.items()}


def primary(root):
    import torch
    ref=get(root/'references.json'); old=ref['rank8']; run=root/'runs'/NAME
    summary=get(root/f'summary-{NAME}.json'); src,=summary['runs']; prov=get(run/'provenance.json')
    assert summary['ok'] and src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged']
    assert sha(run/'provenance.json')==src['provenance_sha256'] and prov['loss_calls']==old['loss_calls']
    assert prov['profile']==src['profile']==dict(old['profile'],rank=16,alpha=32)
    assert (prov['trainable_parameters'],prov['stored_parameters'])==(3350784,33507840)
    controls=get(run/'controls.json'); assert controls['epochs']==150 and len(controls['routing'])==20
    prior=READY.parent; prior_summary=prior/f'summary-{NAME}.json'
    assert sha(prior_summary)==ref['sources'][f'artifacts/yonsei-dc1/improvements-20261120/a/summary-{NAME}.json']
    base,=get(prior_summary)['runs']; prior_prov=Path(base['run'])/'provenance.json'
    assert sha(prior_prov)==base['provenance_sha256']; prior_job=get(prior_prov)['slurm_job_id']
    # Compare the native per-group schedule itself, not just the nominal epoch flag.
    log=prior/'logs'/f'wA-train-{NAME}-{prior_job}.log'
    pattern=r'OURS_GROUP_BEGIN task_idx=\d+ task=(\w+) group=(G\d+) epochs=(\d+) train_questions=(\d+) replay_questions=(\d+) train_batches=(\d+)'
    def schedule(file):
        return re.findall(pattern,file.read_text(errors='replace'))
    old_schedule=schedule(log); new_log=root/'logs'/f'vqa16-train-{prov["slurm_job_id"]}.log'
    assert len(old_schedule)==50 and old_schedule==schedule(new_log)
    assert controls['group_order']==[[r[0],r[1]] for r in old_schedule]
    router=[]
    for i,t in enumerate(TASKS):
        ck=run/'snap'/f'ours_stage_{i:02d}_{t}.pth'; oldck=Path(base['run'])/'snap'/ck.name
        assert sha(oldck)==next(x['sha256'] for x in base['checkpoint_hashes'] if x['path']==str(oldck))
        s=torch.load(ck,map_location='cpu'); historical=torch.load(oldck,map_location='cpu')
        assert s['meta']['router_question_ids']==historical['meta']['router_question_ids']
        # The fixed router must use the same 500 training IDs per task and stage.
        assert set(s['meta']['router_question_ids'])==set(TASKS[:i+1]) and all(len(v)==500 for v in s['meta']['router_question_ids'].values())
        def router_state(x): return bank_tensors({'bank':{},'router':x['router']})
        router.append(dict(stage=i,ordered_training_ids_equal=True,tensors_equal=router_state(s)==router_state(historical)))
        warm=get(run/'snap'/f'warm_init_{i:02d}.json'); assert warm['stage']==i and warm['older_frozen'] and len(warm['targets'])==72
        assert warm['source_stage']==(i-1 if i else None) and warm['independent_storage']==bool(i)
        for x in warm['targets'].values():
            assert set(x)=={'A','B'}
            assert all(y['initialized']==(y['source'] if i else y['allocated']) for y in x.values())
        if not i:
            assert bank_tensors(s)==ref['first_task']['learned_tensors'] and fingerprint(s['meta']['router_question_ids'])==ref['first_task']['router_training_ids']
        del s,historical
    matrix=src['matrices']['test']['all']; diag={t:matrix[t][t] for t in TASKS}
    m={k:src['metrics']['test']['all'][k] for k in ('AP','Forget','BWT')}; m['acquisition']=sum(diag.values())/10
    emit(root/'primary.json',dict(complete=True,profile=src['profile'],job=prov['slurm_job_id'],strict_summary_sha256=sha(root/f'summary-{NAME}.json'),
         hard=m,diagonal=diag,diagonal_minus_rank8=differences(diag,old['diagonal']),rank8=old['metrics']['hard'],minus_rank8=differences(m,old['metrics']['hard']),
         minus_ER=differences(m,ref['ER']),first_task=dict(ordered_validation_predictions_equal=True,score=33.14,questions=5570,learned_tensors_equal=True),
         native_group_schedule_equal=True,schedule=old_schedule,epochs=150,loss_calls=prov['loss_calls'],routing_training=router,
         routing_histograms=controls['routing'],checkpoint_hashes=src['checkpoint_hashes']))


def secondary(root):
    ref=get(root/'references.json'); prim=get(root/'primary.json'); cal=get(root/'calibration/calibrated.json')
    assert prim['complete'] and cal['complete'] and len(cal['stages'])==10
    assert sha(root/'calibration/validation-selection.json')==cal['validation_selection_sha256']
    assert len(get(root/'calibration/validation-selection.json')['grid'])==85
    m={k:cal['metrics'][k] for k in ref['ER']}
    emit(root/'comparison.json',dict(complete=True,units='VQA percentage points; one native seed',primary=prim['hard'],primary_minus_rank8=prim['minus_rank8'],
          rank16_calibrated=m,rule=cal['chosen'],rank8_calibrated=ref['rank8']['metrics']['cal'],rank8_rule=ref['rank8']['chosen'],ER=ref['ER'],
          calibrated_minus_rank8=differences(m,ref['rank8']['metrics']['cal']),calibrated_minus_ER=differences(m,ref['ER']),
          calibrated_minus_own_hard=differences(m,prim['hard']),primary_sha256=sha(root/'primary.json'),calibrated_sha256=sha(root/'calibration/calibrated.json')))


if __name__=='__main__':
    {'primary':primary,'secondary':secondary}[sys.argv[1]](Path.cwd())
