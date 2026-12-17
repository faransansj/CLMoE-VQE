#!/usr/bin/env python3
"""Compare the two approved interventions to their own certified controls.

A fold is not a seed; D candidate recall is not class accuracy. A requested
panel is written only when every paired run for that panel has passed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

from ours_tables import atomic_write, object_pairs, require, table, validate_training


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=object_pairs)


def full_row(root):
    require(root.get('ok') is True and len(root['runs']) == 1, 'Expected one certified A run')
    row, = root['runs']
    require(row['diagnostic_only'] is False, 'A smoke or diagnostic cannot enter this comparison')
    return row


def measures(run, subset):
    values = run['metrics']['test'][subset]
    tasks = run['profile']['tasks'][(0 if subset == 'all' else 1):]
    matrix = run['matrices']['test'][subset]
    result = {key: values[key] for key in ('AP', 'Forget', 'BWT')}
    result['학습 직후 평균'] = mean(matrix[t][t] for t in tasks)
    if 'supplementary_6type_AP' in values:
        result['보조 6-type AP'] = values['supplementary_6type_AP']
    return result


def a_panel(original, experiment, composition, workstation_vqa=False):
    jobs = {j['run']: j for j in load(original / 'submitted-a-jobs.json')['jobs']}
    rows, inputs = [], []
    for short, folds in [('VQA', range(1, 6)), ('NQA', range(5))]:
        names = ([f'A-{short}-COMP-G{fold}' for fold in folds] if composition else [f'A-{short}-STD'])
        pairs = []
        for name in names:
            baseline_path = original / Path(jobs[name]['summary']).name
            baseline_bytes = baseline_path.read_bytes()
            old = full_row(json.loads(baseline_bytes, object_pairs_hook=object_pairs))
            path = experiment / 'a' / f'summary-{name}.json'
            mirror = workstation_vqa and short == 'VQA'
            if mirror:
                path = experiment / 'a' / 'workstation-verification' / f'{name}.json'
            doc = load(path)
            new, proof = full_row(doc), doc['pairing']
            require(old['run'] == jobs[name]['output'] and old['run'] != new['run'], name + ': run identity')
            require(proof['baseline_summary_sha256'] == hashlib.sha256(baseline_bytes).hexdigest(),
                    name + ': different baseline summary')
            tasks = old['profile']['tasks']
            if mirror:
                tools = Path(__file__).resolve().parent / 'yonsei_dc1' / 'ours'
                require(doc['authority'] == 'independent-workstation-verification; not Slurm collector'
                        and doc['slurm_job'] is None and Path(new['run']).name == name,
                        name + ': wrong independent verification identity')
                for key, script in [('local_verifier_sha256', 'a_warm/verify_mirror.py'),
                                    ('native_verifier_sha256', 'summarize_ours_vlt5.py')]:
                    require(doc[key] == hashlib.sha256((tools / script).read_bytes()).hexdigest(),
                            name + ': unexpected verifier ' + script)
                require([s['stage'] for s in proof['stage_proofs']] == list(range(len(tasks)))
                        and all(s['initialized_factors'] == 144 and s['learned_B_tensors_changed'] > 0
                                for s in proof['stage_proofs']) and proof['ordered_coverage'],
                        name + ': missing independent inheritance/coverage evidence')
            else:
                require(proof['treatment'] == 'previous-task-qv-A-and-B' and proof['baseline_run'] == old['run']
                        and [s['task'] for s in proof['stage_proofs']] == tasks and proof['ordered_coverage'],
                        name + ': wrong treatment, baseline or stage coverage')
            for run in (old, new):
                validate_training(name, run)
            for key, value in old['profile'].items():
                require(new['profile'].get(key) == value, f'{name}: profile mismatch: {key}')
            for key in ('trainable_parameters', 'stored_parameters', 'router_memory_bytes'):
                require(old['resources'][key] == new['resources'][key], f'{name}: resource mismatch: {key}')
            pairs.append((old, new))
            inputs.append(f'{name}: {baseline_path.name} / {path.relative_to(experiment)}')
        for subset in (('all', 'novel', 'seen') if composition else ('all',)):
            old_values, new_values = zip(*[(measures(old, subset), measures(new, subset)) for old, new in pairs])
            for metric in old_values[0]:
                old_mean, new_mean = (mean(v[metric] for v in values) for values in (old_values, new_values))
                rows.append([short, subset, metric, f'{old_mean:.4f}', f'{new_mean:.4f}', f'{new_mean-old_mean:+.4f}'])
    title = 'Composition (5개 fold의 비가중 평균)' if composition else 'Standard (설정별 1 seed)'
    if workstation_vqa:
        title += ' — VQAv2는 독립 워크스테이션의 원 검증기 결과, NExT-QA는 Slurm 집계'
    return (f'## A. {title}\n\nNative test scorer. Forget는 낮을수록 좋다. Novel/Seen 대각선과 AP는 task 0 제외.\n\n'
            + table(['데이터', '대상', '지표', 'Zero-delta', '직전 Q/V 복사', '차이'], rows)
            + '\n근거 파일:\n' + '\n'.join('- ' + line for line in inputs))


def d_panel(original, experiment):
    report = load(experiment / 'd' / 'aggregate.json')
    require(report.get('complete') is True, 'Incomplete top-2 evaluation')
    rows = {(r['setting'], r['seed']): r for r in report['rows']}
    seeds = list(range(1993, 1998))
    require(len(report['rows']) == 10 and set(rows) == {(s, i) for s in ('A20', 'V5') for i in seeds},
            'Missing or duplicate D seed')
    prior = load(original / 'sema-complete-results-compact.json')
    require(prior['full_ok'] is True, 'Incomplete original D campaign')
    baseline = {r['setting']: r for r in prior['main_five_seed'] if r['method'] == 'ours'}
    comparison, retrieval = [], []
    for setting in ('A20', 'V5'):
        base = baseline[setting]
        require(base['seeds'] == seeds, setting + ': original seed order differs')
        group = [rows[setting, seed] for seed in seeds]
        native, top2, hit1, hit2, evaluated = [], [], [], [], []
        for r, original_acc in zip(group, base['micro_final']['values']):
            n = r['n']
            a, b, c, d = (r[k] for k in ('correct_native', 'correct_top2', 'task_hits_native', 'task_hits_top2'))
            require(n > 0 and 0 <= a <= c <= d <= n and 0 <= b <= d, 'Impossible D counts')
            require(b-a == r['rescued']-r['lost'] and d-c == r['rank2_recovered'], 'Unpaired D deltas')
            # The original published micro accuracy is rounded to 2 decimals.
            require(abs(100*a/n - original_acc) <= 0.00500001, r['run_id'] + ': original native accuracy mismatch')
            for series, count in zip((native, top2, hit1, hit2, evaluated), (a, b, c, d, r['second_evaluated'])):
                series.append(100*count/n)
        comparison.append([setting, f'{mean(native):.3f} ± {pstdev(native):.3f}', f'{mean(top2):.3f} ± {pstdev(top2):.3f}',
                           f'{mean(b-a for a,b in zip(native,top2)):+.3f}', sum(r['rescued'] for r in group), sum(r['lost'] for r in group)])
        misses = sum(r['n']-r['task_hits_native'] for r in group)
        recovered = sum(r['rank2_recovered'] for r in group)
        retrieval.append([setting, f'{mean(hit1):.3f}', f'{mean(hit2):.3f}',
                          f'{100*recovered/misses:.3f}' if misses else '—', f'{mean(evaluated):.3f}'])
    return ('## D. 최종 체크포인트, 과제 ID 없는 분류\n\n같은 5개 seed의 native micro 평균 ± 모집단 표준편차. '
            '고친/잃은 수는 5개 seed의 문항-실행 쌍 합계다.\n\n'
            + table(['데이터', '기존 top-1 (%)', 'no-ID top-2 (%)', '짝 차이 (pp)', '고친 정답 수', '잃은 정답 수'], comparison)
            + '\n정답 과제의 후보 포함 여부는 클래스 정답률과 구분한다.\n\n'
            + table(['데이터', 'task hit@1 (%)', 'task hit@2 (%)', '기존 과제 오선택 중 rank-2 회수 (%)', '2번째 실행 (%)'], retrieval)
            + '\n근거: d/aggregate.json, sema-complete-results-compact.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--panel', choices=('a-standard', 'a-composition', 'd', 'all'), default='all')
    parser.add_argument('--workstation-vqa', action='store_true',
                        help='Use separately labeled full VQAv2 original-path mirror verification, not a Slurm receipt')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sections = ['# 개선안 짝 비교 (검증된 full 결과만)']
    for panel in (('a-standard', 'a-composition', 'd') if args.panel == 'all' else (args.panel,)):
        sections.append(d_panel(args.original, args.experiment) if panel == 'd'
                        else a_panel(args.original, args.experiment, panel == 'a-composition', args.workstation_vqa))
    atomic_write(args.output, '\n\n'.join(sections) + '\n')
    print('PAIRED_COMPARISON_PASS', args.panel, args.output)


if __name__ == '__main__':
    main()
