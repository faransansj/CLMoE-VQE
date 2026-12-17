#!/usr/bin/env python3
"""Publish a factorial panel only after every paired stream in that panel is certified."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean, pstdev

from compare_ours_improvements import full_row, load, measures
from ours_tables import atomic_write, number, require, table, validate_training


CACHE = Path(__file__).resolve().parents[1] / 'artifacts' / 'yonsei-dc1'
FOUR = ('base', 'warm', 'top2', 'both')
SIX = (*FOUR, 'top2_mean', 'both_mean')
PANELS = ('a-vqa-standard', 'a-nqa-standard', 'a-vqa-composition', 'a-nqa-composition', 'd-a20', 'd-v5')
METRICS = {'AP': 'AP ↑', 'acquisition': '학습 직후 ↑', 'Forget': 'max-Forget ↓', 'BWT': 'BWT ↑',
           'supplementary_6type_AP': '보조 6-type AP ↑'}
OLD_KEY = {'acquisition': '학습 직후 평균', 'supplementary_6type_AP': '보조 6-type AP'}


def close(a, b, label, tolerance=1e-8):
    require(math.isclose(number(a, label), number(b, label), rel_tol=0, abs_tol=tolerance), f'{label}: {a} != {b}')


def count(n, label):
    require(type(n) is int and n >= 0, f'{label}: expected nonnegative integer, got {n!r}')
    return n


def paired_row(label, samples, spread=False):
    # Subtract inside each seed/fold before averaging. Never pool examples across seeds for AP.
    columns = list(zip(*samples, strict=True))
    values = [f'{mean(v):.3f}' + (f' ± {pstdev(v):.3f}' if spread else '') for v in columns]
    effects = list(zip(*[(d-a, d-b, d-c, (d-b)-(c-a)) for a, b, c, d in samples], strict=True))
    return [label, *values, *(f'{mean(v):+.3f}' for v in effects)]


def comparison(rows):
    return table(['대상·지표', '기존', '복사만', 'top-2만', '결합', '결합−기존',
                  '결합−복사', '결합−top-2', '상호작용'], rows)


def read_pair(root, branch, name, cells):
    doc = load(root / branch / 'pairs' / (name + '.json'))
    require(doc.get('complete') is True and doc['run_id'] == name and set(doc['cells']) == set(cells),
            name + ': incomplete or unexpected paired evidence')
    return doc


def routing(cells, names, tasks=None):
    n = None
    for name in names:
        r = cells[name]['routing_final']
        size = count(r['n'], name)
        require(size > 0 and n in (None, size), name + ': different final population')
        n = size
        if tasks is not None:
            selected = r['selected_counts']
            require(len(selected) == len(tasks) and sum(count(x, name) for x in selected) == n,
                    name + ': invalid final expert counts')
        if name not in ('base', 'warm'):
            require(count(r['switched'], name) <= count(r['second_evaluated'], name) <= n,
                    name + ': impossible runner-up counts')
    return n


def costs(group, names, tasks=None):
    rows = []
    for key in names:
        rr = [p['cells'][key]['routing_final'] for p in group]
        n = sum(r['n'] for r in rr)
        switches = sum(r['switched'] for r in rr)
        row = [key, str(n), f"{100*sum(r['second_evaluated'] for r in rr)/n:.3f}", f'{100*switches/n:.3f}']
        if tasks is not None:
            other = 'warm' if key.startswith('both') else 'base'
            selected = [sum(v) for v in zip(*(r['selected_counts'] for r in rr), strict=True)]
            native = [sum(v) for v in zip(*(p['cells'][other]['routing_final']['selected_counts'] for p in group), strict=True)]
            # Greatest per-expert increase, not absolute share from unequal task frequencies.
            change = [100*(y-x)/n for x,y in zip(native, selected, strict=True)]
            index = change.index(max(change))
            row.extend([f'{tasks[index]}: {change[index]:+.3f}', f'{100*max(selected)/n:.3f}'])
        rows.append(row)
    keys = ['판정', '최종 문항×실행', '2번째 필요(%)', '교체(%)']
    if tasks is not None:
        keys += ['top-1 대비 선택 점유율 최대 증가(pp)', '최대 점유율(%)']
    return table(keys, rows)


def disagreements(group):
    rows = []
    for bank, cell in [('cold','top2'), ('warm','both')]:
        ds = [p['source'][bank]['sum_mean_disagreement']['all'] for p in group]
        n = sum(p['cells'][cell]['routing_final']['n'] for p in group)
        for p,d in zip(group,ds,strict=True):
            require(0 <= d['different_answer'] <= d['different_expert'] <= p['cells'][cell]['routing_final']['n'],
                    p['run_id'] + ': impossible sum/mean disagreement')
        ne = sum(d['different_expert'] for d in ds)
        na = sum(d['different_answer'] for d in ds)
        rows.append([bank, str(n), f'{ne} ({100*ne/n:.3f}%)', f'{na} ({100*na/n:.3f}%)'])
    return table(['학습', '최종 문항×실행', '판정별 선택 전문가가 다름', '실제 출력 답이 다름'], rows)


def a_panel(args, panel):
    _, short, design = panel.split('-')
    comp = design == 'composition'
    dataset = 'VQAv2' if short == 'vqa' else 'NExT-QA'
    folds = range(1, 6) if short == 'vqa' else range(5)
    names = [f'A-{short.upper()}-{s}' for s in ([f'COMP-G{i}' for i in folds] if comp else ['STD'])]
    jobs = {j['run']: j for j in load(args.original / 'submitted-a-jobs.json')['jobs']}
    group, rows, sensitivity = [], [], []
    for name in names:
        p = read_pair(args.root, 'a', name, SIX)
        cells = p['cells']
        baseline = args.original / Path(jobs[name]['summary']).name
        warm_path = args.previous / 'a' / f'summary-{name}.json'
        warm = load(warm_path)
        require(warm['pairing']['baseline_summary_sha256'] == hashlib.sha256(baseline.read_bytes()).hexdigest(),
                name + ': not the certified predecessor')
        for key, source, path, training in [('base','cold',baseline,full_row(load(baseline))),
                                            ('warm','warm',warm_path,full_row(warm))]:
            validate_training(name, training)
            require(p['source'][source]['summary']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest() and
                    p['source'][source]['provenance_sha256'] == training['provenance_sha256'],
                    name + ': different training/checkpoint provenance')
            require(all(p['profile'].get(k) == v for k,v in training['profile'].items()), name + ': not the native profile')
            for subset in training['metrics']['test']:
                previous = measures(training, subset)
                for metric in METRICS:
                    old = OLD_KEY.get(metric, metric)
                    if old in previous:
                        close(cells[key]['metrics'][subset][metric], previous[old], f'{name}/{key}/{subset}/{metric}')
        routing(cells, SIX, p['profile']['tasks'])
        for key, normed in [('top2','top2_mean'), ('both','both_mean')]:
            require(cells[normed]['routing_final']['second_evaluated'] <= cells[key]['routing_final']['second_evaluated'],
                    f'{name}: mean must not require more runner-up calls than sum')
        group.append(p)
    for subset in (('all', 'novel', 'seen') if comp else ('all',)):
        for k, label in METRICS.items():
            if k == 'supplementary_6type_AP' and not (short == 'vqa' and subset != 'all'):
                continue
            lines = [[number(p['cells'][c]['metrics'][subset][k], p['run_id']) for c in SIX] for p in group]
            title = f'{subset} {label}'
            rows.append(paired_row(title, [x[:4] for x in lines]))
            sensitivity.append([title, f'{mean(x[4] for x in lines):.3f}', f'{mean(x[4]-x[2] for x in lines):+.3f}',
                                f'{mean(x[5] for x in lines):.3f}', f'{mean(x[5]-x[3] for x in lines):+.3f}'])
    descriptor = '5개 object fold 비가중 평균(5개 seed 아님)' if comp else f"표준, 단일 seed {group[0]['profile']['seed']}"
    kind = ('novel/seen은 첫 과제를 제외한다; VQAv2 6종은 보조 지표다. ' if comp else '')
    return '\n\n'.join([f'## {dataset}: {descriptor}', kind+'주 판정은 EOS 포함 로그확률 합. 차이는 점수 단위다.',
        comparison(rows), '같은 생성 토큰·로그확률을 사용한 민감도: 각 결정의 답을 원래 scorer로 다시 채점했다.',
        table(['대상·지표','top-2만(평균)','평균−합','결합(평균)','평균−합'], sensitivity),
        '최종 stage. 필요 비율은 규칙 단독 적용 시의 수치다. 두 규칙의 실제 후보 실행은 합 판정과 공유한다.',
        costs(group, ('top2','both','top2_mean','both_mean'), group[0]['profile']['tasks']),
        disagreements(group),
        '원자료: ' + ', '.join(f'[{n}](a/pairs/{n}.json)' for n in names)])


def d_panel(args, panel):
    setting = panel.split('-')[1].upper()
    previous = load(args.previous / 'd' / 'aggregate.json')
    require(previous.get('complete') is True, 'Incomplete historical top-2 panel')
    old = {r['run_id']: r for r in previous['rows']}
    require(len(old) == len(previous['rows']) == 10, 'Incomplete or duplicate previous D seeds')
    paths = sorted((args.root/'d').glob(f'aggregate-{setting}-*.json'))
    require(paths, setting + ': no independent raw prediction recomputation')
    proof = load(paths[0])
    require(proof.get('complete') is True and proof['setting'] == setting and proof['seeds'] == list(range(1993,1998))
            and len(proof['rows']) == 5, setting + ': incomplete final recomputation')
    certified = {r['run_id']:r for r in proof['rows']}
    changes = {k:[0,0] for k in ('base','warm','top2')}
    group, finals, averages, seedrows = [], [], [], []
    for seed in range(1993, 1998):
        name = f'D-OURS-{setting}-s{seed}'
        p = read_pair(args.root, 'd', name, FOUR)
        cells, ref = p['cells'], old[name]
        cert = certified[name]
        require(cert['pair_sha256'] == hashlib.sha256((args.root/'d'/'pairs'/f'{name}.json').read_bytes()).hexdigest()
                and cert['cells'] == cells, name + ': independent evidence refers to another pair')
        for key, totals in changes.items():
            tr = cert['final_transitions'][key+'->both']
            got, lost = count(tr['rescued'],name), count(tr['harmed'],name)
            require(got-lost == cells['both']['correct']-cells[key]['correct'], name+': bad paired transitions')
            totals[0] += got
            totals[1] += lost
        require((p['setting'], p['seed']) == (setting, seed) and ref['parity_exact'] is True,
                name + ': incorrect seed or uncertified reference')
        n = routing(cells, ('top2','both'))
        require(ref['n'] == n and (cells['base']['correct'], cells['top2']['correct']) ==
                (ref['correct_native'], ref['correct_top2']), name + ': historical predictions disagree')
        for key in ['second_evaluated','switched']:
            require(ref[key] == cells['top2']['routing_final'][key], name + ': historical routing differs')
        exact, curve_means = [], []
        for key in FOUR:
            cell = cells[key]
            require(cell['n'] == n and count(cell['correct'], name) <= n, name + ': bad final count')
            curve = cell['micro_curve']
            require(len(curve) == (20 if setting == 'A20' else 5) and
                    all(0 <= number(v,name) <= 100 for v in curve), name + ': incomplete stage curve')
            acc = 100*cell['correct']/n
            close(acc, curve[-1], name+': rounded final micro', tolerance=0.00500001)
            close(curve[0], cells['base']['micro_curve'][0], name+': stage 0 no-op')
            exact.append(acc)
            curve_means.append(mean(curve))
        finals.append(exact)
        averages.append(curve_means)
        seedrows.append(paired_row(str(seed), [exact]))
        group.append(p)
    return '\n\n'.join([f'## {setting}: 원래 5개 seed',
        '각 조건은 seed 평균 ± 모집단 표준편차. 최종 sample-micro는 정답 수/문항 수, Ā는 native stage-micro의 평균이다. 효과는 같은 seed의 짝 차이다.',
        comparison([paired_row('최종 A_N ↑', finals, True), paired_row('단계 평균 Ā ↑', averages, True)]),
        'seed별 최종 sample-micro (%)', comparison(seedrows), '최종 stage의 실제 2순위 판단 비용',
        costs(group, ('top2','both')), '같은 문항이 결합 조건에서 바뀐 방향(5개 seed의 문항×실행 수; 중복 없는 이미지 수가 아님).',
        table(['비교 대상 → 결합','오답 → 정답','정답 → 오답'], [[k,str(v[0]),str(v[1])] for k,v in changes.items()]),
        '원자료: ' + ', '.join(f"[{p['run_id']}](d/pairs/{p['run_id']}.json)" for p in group)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=CACHE/'ours-campaign')
    parser.add_argument('--previous', type=Path, default=CACHE/'improvements-20261120')
    parser.add_argument('--root', type=Path, default=CACHE/'factorial-20261123')
    parser.add_argument('--panel', choices=(*PANELS,'all'), default='all')
    args = parser.parse_args()
    panels = PANELS if args.panel == 'all' else [args.panel]
    output = args.root / ('comparison.md' if args.panel == 'all' else f'comparison-{args.panel}.md')
    body = ['# Q/V 복사 × no-ID top-2: 짝지은 4조건 비교',
            '결합−단독은 해당 단독 방법에 다른 처리를 추가했을 때의 변화다. 상호작용 = (결합−복사만)−(top-2만−기존). '
            '상호작용의 부호가 결합 조건의 1위 여부 또는 통계적 유의성을 뜻하지는 않는다.']
    for panel in panels:
        body.append((a_panel if panel.startswith('a-') else d_panel)(args, panel))
    atomic_write(output, '\n\n'.join(body) + '\n')
    print('FACTORIAL_COMPARISON_PASS', args.panel, output)


if __name__ == '__main__':
    main()
