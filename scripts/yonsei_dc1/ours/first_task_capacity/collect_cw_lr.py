"""Certify the two authorized CW runs against the existing seed-10 first-stage checkpoint."""
import argparse
import gzip
import json
import math
import re
from pathlib import Path

from collect import check, get, sha


BASE = 'first-task-capacity-20261126/nextqa-r8-2915289'
REFERENCE = 'first-task-reference-20261126/nextqa-2915282/summary.json'
BASE_SCORE = 10.566186266945982
REFERENCE_SCORE = 12.861083116794026


def scheduler_windows(path):
    with gzip.open(path / 'slurm.log.gz', 'rt') as f:
        text = f.read()
    return list(zip(map(int, re.findall(r'Total Iters: (\d+)', text)),
                    map(int, re.findall(r'Warm up Iters: (\d+)', text)), strict=True))


def schedules(segments, controls, windows, lr):
    summaries = []
    groups = list(dict.fromkeys(k.split(':')[0] for k in controls['group_epoch_order']))
    for group, segment, (steps, warmup) in zip(groups, segments, windows, strict=True):
        used = segment['used_lrs']
        count = sum(controls['epochs'][f'{group}:{e}']['updates'] for e in range(3))
        check(segment['optimizer'] == 'AdamW' and segment['scheduler'] == 'LambdaLR', 'Not native AdamW/LambdaLR')
        check(len(used) == count and segment['base_lrs'] == [lr, lr], 'Wrong base LR or step count')
        for t, rates in enumerate(used):
            multiplier = t / warmup if t < warmup else max(0, (steps - t) / (steps - warmup))
            check(len(rates) == 2 and all(math.isclose(rate, lr * multiplier, rel_tol=1e-14) for rate in rates),
                  f'Applied rate differs at {group} update {t}')
        summaries.append(dict(group=group, scheduler_steps=steps, warmup=warmup, actual_updates=count,
                              zero_lr_updates=sum(r[0] == 0 for r in used), peak_lr=max(r[0] for r in used)))
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('evidence', type=Path)
    root = ap.parse_args().evidence
    baseline, reference = root.parent / BASE, root.parent / REFERENCE
    check(sha(baseline / 'provenance.json') == '7e048a46d68c1501eac315fa90389cf6132ec644e5ef3f537238b09c617edf95', 'Baseline provenance changed')
    check(sha(baseline / 'controls.json') == '3513edb5d4fdfb87ab39974f90586500a6e5e451df2e34a10acdf96fdf337a6f', 'Baseline controls changed')
    check(sha(baseline / 'initialization.json') == '93d19b4300c21580a72a8ba2321cd140113949e4b5e0ee0d70f6c87f75fedc96', 'Baseline initialization changed')
    check(sha(reference) == 'e0aefd1975c780c7a00833d3e2dd950afeaf1552f78bcbee94579fa8dedc0817', 'Frozen reference changed')
    b, c, ref = get(baseline / 'provenance.json'), get(baseline / 'controls.json'), get(reference)
    bref = b['evaluation_rows'][0]['result']
    check(c['final_score'] == BASE_SCORE == bref['scores']['CW'], 'Baseline endpoint changed')
    windows = scheduler_windows(baseline)
    check(windows == [(204, 20), (33, 3), (81, 8), (42, 4), (138, 13)], 'Baseline scheduler windows changed')
    check(ref['ordered_ids_sha256'] == c['final_validation']['ids_sha256'] and
          all(v['score'] == REFERENCE_SCORE and v['strict_reload'] for v in ref['methods'].values()), 'Reference mismatch')
    driver = sha(root / 'runtime/run.py')
    for line in (root / 'launch.sha256').read_text().splitlines():
        digest, name = line.split()
        check(sha(root / 'runtime' / name) == digest, 'Wrong archived launch source')
    for name, path in [('ours_trainer.py', 'src'), ('ours_vlt5.py', 'nextqa'), ('vqa_model_nextqa.py', 'nextqa'), ('trainer_base.py', 'nextqa')]:
        check(sha(root / 'runtime' / name) == b['source_files_sha256'][f'VL-T5/{path}/{name}'], 'Wrong native source ' + name)
    check(sha(root / 'runtime/run_ours_vlt5.py') == b['runtime_tools_sha256']['ours/run_ours_vlt5.py'], 'Wrong certified BF16 wrapper')
    rows = [line.split() for line in (root / 'rates.tsv').read_text().splitlines()]
    check([float(lr) for lr, _ in rows] == [3e-4, 1e-3] and len({j for _, j in rows}) == 2, 'Expected exactly two distinct jobs')
    runs = []
    for rate, job in rows:
        lr = float(rate)
        folder = root / f'nextqa-r8-{job}'
        p, control = get(folder / 'provenance.json'), get(folder / 'controls.json')
        controller = (folder / 'controller.txt').read_text()
        check(all(s in controller for s in (f'JobId={job} ', 'JobState=COMPLETED ', 'ExitCode=0:0 ')), 'Unsuccessful Slurm job')
        check(p['ok'] and p['status'] == 'completed' and p['slurm_job_id'] == job == control['job_id'], 'Incomplete training')
        check(sha(folder / 'initialization.json') == sha(baseline / 'initialization.json'), 'Initial weights, factors or RNG changed')
        segments = control.pop('optimizer_schedule')
        check(control == dict(c, driver_sha256=driver, job_id=job, final_score=control['final_score']), 'Unmatched data, batches, targets or trainable capacity')
        check(p['profile'] == dict(b['profile'], lr=lr) and p['loss_calls'] == 513, 'Changed profile or BF16 loss count')
        for key in ('model_files_sha256', 'source_files_sha256', 'runtime_tools_sha256', 'source_patches', 'executable',
                    'gpu', 'env_freeze', 'python', 'torch', 'transformers', 'trainable_parameters', 'stored_parameters', 'router_memory_bytes'):
            check(p[key] == b[key], 'Changed ' + key)
        ckpts = p['checkpoint_writes']
        check([Path(v['path']).name for v in ckpts] == ['ours_stage_00_CW.pth', 'ours_final.pth'], 'Wrong checkpoints')
        snap = Path((root / 'remote-root.txt').read_text().strip()) / folder.name / 'snap'
        for key, output in [('native_train_argv', snap), ('argv', snap.parent)]:
            argv = b[key].copy()
            argv[argv.index('--lr') + 1] = str(lr)
            argv[argv.index('--output') + 1] = str(output)
            check(argv == p[key], 'Changed flags: ' + key)
        for ckpt in ckpts:
            name = Path(ckpt['path']).name
            check(Path(ckpt['path']) == snap / name and sha(folder / 'snap' / name) == ckpt['sha256'], 'Invalid checkpoint ' + name)
        check(set(p['json_artifacts_sha256']) == set(b['json_artifacts_sha256']), 'Wrong evaluation artifacts')
        for file, digest in p['json_artifacts_sha256'].items():
            check(sha(folder / 'snap' / file) == digest, 'Invalid JSON artifact ' + file)
        check(len(p['evaluation_rows']) == 1 and p['evaluation_rows'][0]['kwargs'] == {'split': 'val'}, 'Not single validation endpoint')
        final = p['evaluation_rows'][0]['result']
        score = control['final_score']
        check(math.isfinite(score) and final == dict(bref, scores={'CW': score}, predictions=final['predictions']), 'Not matched native CW evaluation')
        check(final['predictions'].keys() == bref['predictions'].keys() and len(final['predictions']) == 1928, 'Wrong predictions')
        check(get(folder / 'snap/val_results_matrix.json') == {'CW': {'CW': score}} and
              get(folder / 'snap/val_predictions_stage_00.json') == final['predictions'], 'Snapshot disagrees with native result')
        check(scheduler_windows(folder) == windows, 'Changed scheduler windows')
        observed = schedules(segments, control, windows, lr)
        files = {str(f.relative_to(folder)): sha(f) for f in sorted(folder.rglob('*')) if f.is_file()}
        runs.append(dict(job=job, lr=lr, evidence=folder.name, native_val_wups=score, minus_baseline=score - BASE_SCORE,
                         minus_ER=score - REFERENCE_SCORE, minus_SCoT=score - REFERENCE_SCORE,
                         changed_answers_vs_baseline=sum(a != bref['predictions'][qid] for qid, a in final['predictions'].items()),
                         actual_optimizer_schedule=observed, sha256=files))
    result = dict(endpoint='CW stage zero final native validation WUPS, 0–100', seed=10, train_examples_per_epoch=13552,
                  validation_examples=1928, optimizer_updates=513, primary_lr=1e-4, baseline=BASE, baseline_score=BASE_SCORE,
                  reference=REFERENCE, reference_score=REFERENCE_SCORE, reference_methods=list(ref['methods']),
                  schedule_evidence='Each pre-step LR of both AdamW groups measured for both new jobs and checked against the same unit schedule. Archived job 2915289 has scheduler windows/logs and update counts but no per-step LR trace.', runs=runs)
    scoreboard = root / 'scoreboard.json'
    if scoreboard.exists():
        check(result == get(scoreboard), 'Existing scoreboard disagrees; not overwritten')
    else:
        with scoreboard.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    for run in runs:
        print(run['job'], run['lr'], run['native_val_wups'], run['minus_baseline'], run['minus_ER'])


if __name__ == '__main__':
    main()
