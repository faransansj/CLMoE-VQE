import csv
import hashlib
import json
import random

import pytest

from scripts.stage0_come import video_scoring as v


def _write_trace(directory, rows):
    directory.mkdir()
    data = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    (directory / 'predictions.jsonl').write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def study(tmp_path, monkeypatch):
    # Nine questions across eight tasks. CW includes a Unicode exact match and an error.
    tasks = v.s.TASKS
    csv_rows = [('10', '0', tasks[0], ' STRASSE  jetzt '), ('20', '0', tasks[0], 'quiet')]
    csv_rows += [(str(10 * i), '1', t, 'go') for i, t in enumerate(tasks[1:], 1)]
    val = tmp_path / 'val.csv'
    with val.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('video', 'qid', 'type', 'answer'))
        writer.writerows(csv_rows)
    source, trace = [], []
    for i, stage in enumerate(tasks):
        for vid, qid, task, gold in csv_rows:
            if task not in tasks[:i + 1]:
                continue
            wrong = (vid, qid) == ('20', '0')
            answer = 'loud' if wrong else 'Straße\tjetzt' if qid == '0' else gold
            row = dict(stage=stage, task=task, phase='post', split='val', tau=None, question_id=f'{vid}_{qid}',
                       answer=answer, wups=.1 if wrong else 1., expert_ids=[0, 1] if i else [0],
                       expert_weights=[.75, .25] if i else [1.], ridge_weight=.4)
            source.append(row)
            trace.append(dict(row, video_id=vid, exact=not wrong))
    src = tmp_path / 'S0-21'
    monkeypatch.setattr(v, 'PREDICTIONS_SHA256', _write_trace(src, source))
    return tmp_path, src, val, trace


def test_final_paired_micro_macro_and_route_mass_follow_question_and_expert(study):
    root, source, val, trace = study
    for row in trace:
        if row['stage'] == 'CH' and row['task'] == 'CW':
            if row['question_id'] == '10_0':
                row.update(answer='wrong', wups=.4, exact=False, expert_ids=[1, 0], ridge_weight=.8)
            else:
                row.update(answer='QUIET', wups=1., exact=True, expert_ids=[0, 2])
    sha = _write_trace(root / 'V1-reroute', trace)
    report = v.comparison(root, source, val, 'V1-reroute')['conditions']['V1-reroute']
    assert report['prediction_sha256'] == sha
    cw = report['by_task']['CW']
    assert (cw['exact_gains'], cw['exact_losses'], cw['changed_answer_pct'], cw['changed_top1_pct']) == (1, 1, 100, 50)
    assert (cw['mean_routing_tv'], cw['mean_abs_ridge_weight_shift']) == pytest.approx((.375, .2))
    assert cw['delta_vs_source'] == pytest.approx(dict(wups_pct=15, exact_pct=0, acquisition=0, BWT=15, max_Forget=-15))
    delta = report['delta_vs_source']
    assert (delta['AP8'], delta['AP7_minus_DB'], delta['final']['wups_pct']) == pytest.approx((15/8, 15/7, 30/9))
    assert report['final']['exact_pct'] == pytest.approx(800/9)
    assert report['by_task']['CH']['max_Forget'] is None


@pytest.mark.parametrize('name,corrupt,error', [
    ('baseline', {'answer': 'GO'}, 'raw answer'),  # Same normalized answer is not a faithful replay.
    ('baseline', {'wups': .999999}, 'WUPS'),
    ('V1-fixed', {'expert_weights': [.749, .251]}, 'fixed route'),
    ('V5-backbone', {'ridge_weight': .401}, 'fixed route'),
    ('V4-reroute', {'expert_ids': [0, 0]}, 'Invalid adaptive route'),
    ('V4-reroute', {'expert_weights': [.8, .25]}, 'Invalid adaptive route'),
    ('V4-reroute', {'expert_weights': [.25, .75]}, 'top-1'),
    ('V3-reroute', {'video_id': '20'}, 'source video'),
    ('V5-head', {'exact': 1}, 'exact flag'),
])
def test_wrong_pair_or_invalid_condition_evidence_rejected(study, name, corrupt, error):
    root, source, val, trace = study
    trace[-1].update(corrupt)
    _write_trace(root / name, trace)
    with pytest.raises(ValueError, match=error):
        v.comparison(root, source, val, name)


def test_baseline_allows_roundoff_in_route_but_measures_actual_shift(study):
    root, source, val, trace = study
    trace[-1].update(expert_weights=[.7500005, .2499995], ridge_weight=.4000005)
    _write_trace(root / 'baseline', trace)
    stats = v.comparison(root, source, val, 'baseline')['conditions']['baseline']['by_task']['CH']
    assert stats['changed_top1_pct'] == 0
    assert (stats['mean_routing_tv'], stats['mean_abs_ridge_weight_shift']) == pytest.approx((5e-7, 5e-7))


@pytest.mark.parametrize('fault', ['reordered', 'missing', 'extra'])
def test_one_to_one_pairing_checks_order_and_length(study, fault):
    root, source, val, trace = study
    if fault == 'reordered':
        trace[0], trace[1] = trace[1], trace[0]
    elif fault == 'missing':
        trace.pop()
    else:
        trace.append(trace[-1])
    _write_trace(root / 'baseline', trace)
    with pytest.raises(ValueError):
        v.comparison(root, source, val, 'baseline')


def test_source_must_be_pinned_and_cover_all_csv_ids(study):
    root, source, val, trace = study
    with val.open('a') as f:
        f.write('999,0,CW,absent from predictions\n')
    with pytest.raises(ValueError, match='population'):
        v.comparison(root, source, val, 'baseline')
    with (source / 'predictions.jsonl').open('ab') as f:
        f.write(b'{}\n')
    with pytest.raises(ValueError, match='SHA-256'):
        v.comparison(root, source, val, 'baseline')


def test_single_condition_validates_same_seeded_donor_cycle_as_combined_report(study):
    root, source, val, trace = study
    # Extra annotation-only videos must not enter the native val denominator or donor cycle.
    with val.open('a') as f:
        f.write('999,0,TP,outside the published eight tasks\n')
    videos = sorted({r['video_id'] for r in trace})
    random.Random(10).shuffle(videos)
    cycle = dict(zip(videos, videos[1:] + videos[:1]))
    swapped = [dict(r, video_id=cycle[r['video_id']]) for r in trace]
    for name in v.CONDITIONS:
        _write_trace(root / name, swapped if name.startswith('V2-') else trace)
    single = v.comparison(root, source, val, 'V2-fixed')
    combined = v.comparison(root, source, val)
    assert single['conditions']['V2-fixed'] == combined['conditions']['V2-fixed']
    assert combined['conditions']['baseline']['final']['mean_routing_tv'] == 0
    # Reversing the cycle preserves *all* no-self and bijection properties. It is still the wrong arm.
    inverse = {v: k for k, v in cycle.items()}
    path = root / 'V2-reroute' / 'predictions.jsonl'
    path.write_text(''.join(json.dumps(dict(r, video_id=inverse[r['video_id']])) + '\n' for r in trace))
    with pytest.raises(ValueError, match='source video'):
        v.comparison(root, source, val, 'V2-reroute')
