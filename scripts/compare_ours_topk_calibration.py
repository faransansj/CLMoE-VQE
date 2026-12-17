#!/usr/bin/env python3
"""Report validation-selected top-2 only after all 24 banks match their certified pairs."""
import hashlib
import math
from pathlib import Path
from statistics import mean

from compare_ours_factorial import METRICS, load
from ours_tables import atomic_write, number, require, table

CACHE = Path('artifacts/yonsei-dc1')
ROOT = CACHE / 'topk-calib-20261123'
PAIRS = CACHE / 'factorial-20261123/a/pairs'
TRAINING = {'cold': '기존', 'warm': '복사'}


def close_metrics(actual, expected, label):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), label + ': metric keys differ')
        for key in expected:
            close_metrics(actual[key], expected[key], f'{label}/{key}')
    else:
        require(math.isclose(number(actual, label), number(expected, label), rel_tol=0, abs_tol=1e-9),
                f'{label}: {actual} != {expected}')


def read_banks(name):
    path = PAIRS / (name + '.json')
    pair = load(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(pair['complete'] and pair['attempt'] == 'full02' and pair['run_id'] == name, 'Invalid pair: ' + name)
    result = {}
    for init, keys in [('cold', ('base', 'top2', 'top2_mean')), ('warm', ('warm', 'both', 'both_mean'))]:
        bank_path = ROOT / 'banks' / name / init / 'calib.json'
        require(bank_path.is_file(), f'Missing calibration result: {bank_path}')
        d = load(bank_path)
        require(d['complete'] and (d['run_id'], d['init']) == (name, init) and d['profile'] == pair['profile'] and
                d['pair_sha256'] == digest and d['test_bank_sha256'] == pair['source'][init]['bank_sha256'],
                f'{name}/{init}: different bank or pair')
        trace = bank_path.with_name('val-decisions.jsonl.gz')
        require(trace.is_file() and hashlib.sha256(trace.read_bytes()).hexdigest() == d['val']['decisions_sha256'],
                f'{name}/{init}: validation trace missing or changed')
        for variant, key in zip(('hard', 'sum', 'mean'), keys):
            close_metrics(d['cells'][variant]['metrics'], pair['cells'][key]['metrics'], f'{name}/{init}/{variant}')
        val = d['val']
        require(len(val['grid']) == len({r['rule'] for r in val['grid']}) == 85 and val['chosen'] in val['grid'] and
                val['grid'][0]['rule'] == 'top1' and val['grid'][0]['objective'] == val['top1_objective'] and
                val['chosen']['objective'] == max(r['objective'] for r in val['grid']), f'{name}/{init}: invalid selection')
        cells = d['cells']
        if val['chosen']['lam'] == 0:
            require(cells['cal'] == cells['hard'], f'{name}/{init}: λ=0 is not top-1')
        close_metrics(d['test_best']['top1_objective'], cells['hard']['metrics']['all']['AP'], 'Test objective')
        require(d['test_best']['objective'] + 1e-9 >= cells['cal']['metrics']['all']['AP'], 'Invalid test bound')
        result[init] = d
    return result


def main():
    sections = ['# VQA: validation 보정 top-2',
                '마지막 단계 validation에서 결정한 규칙을 기존 test 전 단계에 적용한 사후 재생이다. '
                '이전 단계의 보정 수치는 당시 이용 가능했던 데이터로 선택한 온라인 결과가 아니다. '
                '과제 오라클은 생성된 후보만 사용한다(완전한 top-2 과제 오라클의 라우팅 범위 하한, 답 AP의 이론적 상한 아님).']
    rules, rates, directions, bounds = [], [], [], []
    for ds in ('vqa', 'nqa'):
        for design in ('standard', 'composition'):
            comp = design == 'composition'
            folds = range(1, 6) if ds == 'vqa' else range(5)
            names = [f'A-{ds.upper()}-{s}' for s in ([f'COMP-G{i}' for i in folds] if comp else ['STD'])]
            group = [read_banks(name) for name in names]
            rows = []
            for subset in (('all', 'novel', 'seen') if comp else ('all',)):
                for metric, label in METRICS.items():
                    if metric == 'supplementary_6type_AP' and not (ds == 'vqa' and subset != 'all'):
                        continue
                    for init, training in TRAINING.items():
                        def values(variant):
                            return [b[init]['cells'][variant]['metrics'][subset][metric] for b in group]
                        hard, summed, cal, oracle = map(values, ('hard', 'sum', 'cal', 'oracle2'))
                        rows.append([f'{subset} {label}', training, f'{mean(hard):.3f}', f'{mean(summed):.3f}',
                                     f'{mean(cal):.3f}', f'{mean(c-h for c,h in zip(cal,hard)):+.3f}', f'{mean(oracle):.3f}'])
            sections += [f'## {ds}-{design}' + (' · 5-fold 비가중 평균' if comp else ''),
                         table(['대상·지표', '학습', 'top-1', 'top-2(합)', 'top-2(보정)', '보정−top-1', '2순위 과제 오라클(진단)'], rows)]
            for name, bank in zip(names, group):
                for init, d in bank.items():
                    ref = [f'[{name}](banks/{name}/{init}/calib.json)', TRAINING[init]]
                    val = d['val']; r = val['chosen']
                    rules.append([*ref, r['g'], r['lam'], '∞' if r['tau'] is None else r['tau'],
                                  f"{val['top1_objective']:.4f}", f"{r['objective']:.4f}", f"{r['runner_rate']:.2%}"])
                    ctr = d['cells']['cal']['routing_final']; n = ctr['n']
                    rates.append([*ref, n, f"{ctr['second_evaluated']/n:.2%}", f"{ctr['switched']/n:.2%}"])
                    for v in ('sum', 'cal'):
                        dr = d['switch_direction'][v]
                        require(sum(dr[k] for k in ('from_correct', 'to_correct', 'other_wrong')) ==
                                d['cells'][v]['routing_final']['switched'], 'Incomplete switch classification')
                        directions.append([*ref, v, *(dr[k] for k in ('from_correct', 'to_correct', 'other_wrong', 'same_answer'))])
                    best = d['test_best']
                    bounds.append([*ref, best['rule'], f"{best['top1_objective']:.4f}", f"{best['objective']:.4f}"])
    sections += ['## 규칙 선택', 'λ=0: validation에서 top-2 이득을 찾지 못해 top-1을 유지했다.',
                 table(['bank', '학습', 'g', 'λ', 'τ', 'val top-1', 'val 선택', 'val 2순위 실행률'], rules),
                 '## 최종 test all · 보정 규칙 적용 시 비용', table(['bank', '학습', '문항', '2순위 실행률', '교체율'], rates),
                 '## 최종 test all · 교체 방향', '과제 ID는 사후 분류에만 사용한다. 같은 답은 교체 중 중복 집계다.',
                 table(['bank', '학습', '규칙', '정→오', '오→정', '오→다른 오', '같은 답'], directions),
                 '## test 튜닝 상한, 결과 아님', '같은 85개 규칙 중 최종 test all AP를 직접 최대화했다.',
                 table(['bank', '학습', '규칙', 'test top-1 AP', 'test 튜닝 상한, 결과 아님'], bounds)]
    output = ROOT / 'comparison.md'
    atomic_write(output, '\n\n'.join(sections) + '\n')
    print('TOPK_CALIBRATION_PASS', output)


if __name__ == '__main__':
    main()
