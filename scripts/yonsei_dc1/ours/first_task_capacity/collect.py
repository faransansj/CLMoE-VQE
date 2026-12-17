"""Collect only same-population, matched-exposure, native final-stage validation scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'experiments/paper_results/configs/warm_banks.json'
DESIGN = {'vqav2': ('A-VQA-STD', 'q_recognition', 131478, 5570, 4938, ['G1', 'G2', 'G4', 'G5', 'G3']),
          'nextqa': ('A-NQA-STD', 'CW', 13552, 1928, 513, ['G3', 'G2', 'G1', 'G0', 'G4'])}


def get(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def collect(root, ds, dirs, ref):
    run_name, task, population, nval, expected_batches, native_order = DESIGN[ds]
    reference = next(p for p in ref if p['run'] == run_name)
    native_init_path = (ROOT / reference['provenance']).parent / 'snap/warm_init_00.json'
    native_init = get(native_init_path)['targets']
    archived_common = {name: [value['A']['initialized'], value['B']['initialized']] for name, value in native_init.items()}
    runs, controls, starts, provenances = [], [], [], []
    for rank, folder in zip((8, 16), dirs):
        path = root / folder
        c, i, p = (get(path / f'{name}.json') for name in ('controls', 'initialization', 'provenance'))
        controls.append(c); starts.append(i); provenances.append(p)
        controller = (path / 'controller.txt').read_text()
        check(f"JobId={c['job_id']} " in controller and 'JobState=COMPLETED ' in controller and 'ExitCode=0:0 ' in controller, 'Missing successful Slurm receipt')
        check(c['task'] == task and c['dataset'] == ds and c['rank'] == rank and c['alpha'] == 2 * rank, 'Not the requested arm')
        check(p['ok'] and p['status'] == 'completed' and c['job_id'] == p['slurm_job_id'], 'Incomplete training')
        check([Path(v['path']).name for v in p['checkpoint_writes']] == [f'ours_stage_00_{task}.pth', 'ours_final.pth'], 'Unexpected stage count')
        stage = p['checkpoint_writes'][0]
        check(sha(path / 'snap' / Path(stage['path']).name) == stage['sha256'], 'Mirrored final stage checkpoint corrupted')
        profile = p['profile']; native = reference['profile']
        check(profile['tasks'] == [task] and profile['native_order'] == native['tasks'] and profile['first_task_only'], 'Wrong stage')
        for key in ('protocol', 'scope', 'seed', 'epochs', 'train_topk', 'valid_topk', 'mode', 'memory', 'comp_cate', 'router_memory', 'lr'):
            check(profile[key] == native[key], 'Not native: ' + key)
        argv = list(reference['native_train_argv'])
        for flag, val in [('--output', str(Path(p['checkpoint_writes'][0]['path']).parent)), ('--ours_rank', str(rank)), ('--ours_alpha', str(2 * rank)), ('--ours_eval_split', 'val')]:
            argv[argv.index(flag) + 1] = val
        check(argv == p['native_train_argv'], 'Runner deviated from archived warm flags')
        check(len(p['evaluation_rows']) == 1, 'Stage/split count differs')
        final = p['evaluation_rows'][0]['result']; score = final['scores'][task]
        check(final['split'] == 'val' and final['stage_index'] == 0 and final['variant'] == 'native' and set(final['scores']) == {task}, 'Not final native validation')
        ids = final['question_ids'][task]
        check(len(set(ids)) == len(ids) == len(final['predictions']) == nval == c['final_validation']['count'], 'Incomplete validation rows')
        check(final['routing'][task] == {'0': nval} and c['final_score'] == score and math.isfinite(score), 'Wrong routes/score')
        check(c['group_epoch_order'] == [f'{g}:{e}' for g in native_order for e in range(3)], 'Non-native group order')
        for key, row in c['epochs'].items():
            group = key.split(':')[0]
            expected = c['train_partition']['groups'][group]['count']
            check(row['rows'] == expected and row['batches'] == math.ceil(expected / 80), 'Incomplete group/epoch')
            check(row['sampled_targets_sha256'] != hashlib.sha256(b'').hexdigest(), 'No sampled targets observed')
        sums = {k: sum(v[k] for v in c['epochs'].values()) for k in ('batches', 'updates', 'rows')}
        check(sums['batches'] == expected_batches == p['loss_calls'] and sums['rows'] == 3 * population, 'Incorrect first-task budget')
        check(len(i['common_factors']) == 72 and len(i['extra_factors']) == (0 if rank == 8 else 72), 'Incomplete Q/V initialization')
        check(c['qv_trainable'] + c['visual_trainable'] == p['trainable_parameters'], 'Unexpected trainable parameters')
        runs.append(dict(rank=rank, alpha=2*rank, val_score=score, val_questions=nval,
                         job_id=c['job_id'], evidence=folder, checkpoint_writes=p['checkpoint_writes'],
                         qv_trainable=c['qv_trainable'], visual_trainable=c['visual_trainable'],
                         total_trainable=p['trainable_parameters'], gpu=p['gpu'],
                         files={f: sha(path / f) for f in ('initialization.json', 'provenance.json', 'controls.json')}, **sums))
    for key in ('epochs', 'group_epoch_order', 'train_partition', 'final_validation', 'readiness_sha256', 'driver_sha256', 'visual_trainable'):
        check(controls[0][key] == controls[1][key], 'Unmatched A/B ' + key)
    for key in ('pretrained_and_task_initial_state', 'visual_expert', 'common_factors', 'post_init_global_rng'):
        check(starts[0][key] == starts[1][key], 'Unmatched initialization: ' + key)
    check(starts[0]['common_factors'] == archived_common, 'Shared factors differ from certified archived warm initialization')
    for key in ('model_files_sha256', 'source_files_sha256', 'runtime_tools_sha256', 'python', 'gpu', 'torch', 'transformers', 'env_freeze'):
        check(provenances[0][key] == provenances[1][key], 'Unmatched runtime: ' + key)
    check(runs[1]['qv_trainable'] == 2 * runs[0]['qv_trainable'], 'Q/V capacity not doubled')
    check(provenances[0]['evaluation_rows'][0]['result']['question_ids'] == provenances[1]['evaluation_rows'][0]['result']['question_ids'], 'Validation rows differ')
    baseline_answers, wide_answers = [p['evaluation_rows'][0]['result']['predictions'] for p in provenances]
    check(baseline_answers.keys() == wide_answers.keys(), 'Prediction keys differ')
    changed = sum(baseline_answers[qid] != wide_answers[qid] for qid in baseline_answers)
    ref_path = ROOT / f'artifacts/yonsei-dc1/first-task-reference-20261126/{ds}-2915282/summary.json'
    frozen = get(ref_path)
    check((frozen['task'], frozen['stage_index'], frozen['split'], frozen['count'], frozen['seed']) ==
          (task, 0, 'val', nval, native['seed']), 'Reference endpoint differs')
    check(frozen['ordered_ids_sha256'] == controls[0]['final_validation']['ids_sha256'], 'Reference population/order differs')
    methods = {name: v['score'] for name, v in frozen['methods'].items()}
    check(set(methods) == {'ER', 'SCoT-public'} and all(v['strict_reload'] for v in frozen['methods'].values()), 'Reference reload incomplete')
    for run in runs:
        run['minus_reference_points'] = {name: run['val_score'] - score for name, score in methods.items()}
    return dict(task=task, metric='native VQA accuracy (0–100)' if ds == 'vqav2' else 'native WUPS (0–100)',
                seed=reference['profile']['seed'], full_train_rows_per_epoch=population, epochs_per_group=3,
                archived_r8_tensor_comparison=get(root / dirs[0] / 'archived_parity.json'),
                native_warm_init={'path': str(native_init_path.relative_to(ROOT)), 'sha256': sha(native_init_path),
                                  'all_72_common_factors_match_archived_initialization': True},
                group_order=native_order, final_val_delta_points=runs[1]['val_score'] - runs[0]['val_score'],
                changed_decoded_answers=changed, evaluated_answers=nval,
                frozen_references={'methods': methods, 'path': str(ref_path.relative_to(ROOT)), 'sha256': sha(ref_path),
                                   'ordered_ids_sha256': frozen['ordered_ids_sha256'], 'gpu': frozen['gpu'],
                                   'note': 'Separate archived method checkpoints; these are descriptive score gaps, not randomized controls.'},
                controls_verified=['identical backbone and visual initialization', 'all 72 shared Q/V first eight factors equal; B zero',
                    'equal post-init global torch CPU/CUDA RNG; additional A rows use private generator',
                    'dropout off; identical native optimizer/schedule recipe and actual per-epoch updates',
                    'all ordered training batches, sampled target IDs/weights and validation IDs match',
                    'same native standard-task flags, batch/epoch budget, warm source, runtime and GPU model'], runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('runs', nargs=4, help='mirrored dirs: VQA-r8 VQA-r16 NQA-r8 NQA-r16')
    args = parser.parse_args()
    reference = get(CONFIG)
    scores = {ds: collect(args.evidence, ds, args.runs[i:i + 2], reference) for ds, i in [('vqav2', 0), ('nextqa', 2)]}
    result = dict(design='paired first native standard task only; full data; same seed within each dataset',
                  primary_endpoint='native full validation after all five visual groups; no checkpoint selection',
                  warm_bank_config_sha256=sha(CONFIG), datasets=scores,
                  limits=['One native seed per dataset; descriptive paired effects, not seed-level uncertainty.',
                          'Rank-16 is a single widened Q/V factorization at constant alpha/rank, not two independently routed experts.',
                          'Only stage zero: neither later-task transfer/forgetting nor the effect of warm copying or routing is tested.',
                          'Validation is the native development split, not an independent held-out test; archived test scores are not validation comparators.'])
    with (args.evidence / 'scoreboard.json').open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False); file.write('\n')


if __name__ == '__main__':
    main()
