"""Read the local historical controls only. No torch, CUDA, write, or network access."""
import gzip
import json
from pathlib import Path

from standard import ORDER, REPO, REVERSE, need, pinned, read


def inspect():
    art = REPO/'artifacts/yonsei-dc1'
    qv = art/'full-warm-lr1e3-20261126'
    qo = art/'xattn-o-lr1e3-20261127'
    controls = []
    out = {}
    for root,label in ((qv,'qv'),(qo,'qv_o')):
        run = root/'runs/A-NQA-STD'
        cert, = read(root/'summary-A-NQA-STD.json')['runs']
        p = read(pinned(run/'provenance.json',cert['provenance_sha256']))
        cfg = p['profile']
        need(p['ok'] and cert['reload_exact'] and cfg==cert['profile'] and cfg['seed']==10 and cfg['lr']==.001 and cfg['protocol']=='nextqa-standard' and p['gpu']=='NVIDIA GeForce RTX 3090', 'Unexpected historical seed-10 control')
        controls.append(read(run/'controls.json'))
        out[label] = dict(seed=10,lr=cfg['lr'],gpu=p['gpu'],training=p['slurm_job_id'])
    need(all(controls[0][k]==controls[1][k] for k in ('ordered_epochs','epochs','selection','optimizer_used_lrs')), 'Historical schedule/stream was not matched')
    cert = read(qo/'native-certificate.json')
    need(cert['ok'] and cert['full_schedule_equal'] and not any(cert['epoch_digest_differences'].values()) and not cert['stage0_shared_initial_factor_differences'], 'Missing matched-pair certificate')
    vr = art/'improvements-20261120/a/runs/A-VQA-STD/provenance.json.gz'
    with gzip.open(vr,'rt') as f:
        p = json.load(f)
    smoke = read(art/'ours-campaign/A-VQA-STD-LR1E3-smoke/provenance.json')['profile']
    need(p['ok'] and p['gpu']=='NVIDIA GeForce RTX 3090' and p['profile']['lr']==.0001 and p['profile']['scope']=='full' and p['profile']['seed']==66666 and smoke['lr']==.001 and smoke['eval_split']=='val' and smoke['scope']=='smoke','Wrong VQAv2 control or LR sensitivity')
    reverse = {}
    for (ds,init),(hash_,_) in REVERSE.items():
        name = 'A-NQA-STD' if ds=='nextqa' else 'A-VQA-STD'
        cert = read(pinned(ORDER/('a' if init=='cold' else 'warm')/f'summary-{name}.json',hash_))
        src, = cert['runs']
        need(cert['ok'] and src['reload_exact'] and src['profile']['task_order']=='reverse' and src['profile']['lr']==.0001,'Wrong reverse bank')
        reverse[ds+'-'+init] = dict(original=src['run'],checkpoints=len(src['checkpoint_hashes']),matched_local_bank=(ORDER/('a' if init=='cold' else 'warm')/'runs'/name/'snap').is_dir())
    failure = ORDER/'logs/order-train-A-NQA-STD-warm-2863369.log'
    need('RuntimeError: Require exactly one BF16-capable allocated GPU' in failure.read_text(), 'Missing reverse warm failure evidence')
    return dict(historical_only=True, new_runs=0,seed10=out,paired_epochs=len(controls[0]['ordered_epochs']),vqa=dict(gpu=p['gpu'],full_lr=.0001,seed=66666,sensitivity=smoke),reverse=reverse,reverse_warm_nextqa_failure=str(failure.relative_to(REPO)))


if __name__=='__main__':
    print(json.dumps(inspect(),indent=2))
