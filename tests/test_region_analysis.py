import json
import random

import pytest

from scripts.stage0_come import region_analysis as r


@pytest.fixture
def trajectory(monkeypatch):
    # Unequal task sizes distinguish question-micro from eight-type macro means.
    population = {t: [f'{t}-0'] for t in r.s.TASKS}
    population['CW'].append('CW-1')
    monkeypatch.setattr(r.s, '_population', lambda: {t: set(q) for t, q in population.items()})
    rows = []
    for i, stage in enumerate(r.s.TASKS):
        for task in r.s.TASKS[:i + 1]:
            for qid in population[task]:
                ids, weights = ([0], [1.]) if i == 0 else ([0, 1], [.75, .25])
                wups = .5
                if qid == 'CW-0':
                    wups = .75 if i < 2 else .25
                    if i:
                        ids, weights = ([0, 1] if i == 1 else [1, 0]), [.5, .5]
                elif qid == 'CW-1':
                    wups = 0. if i == 0 else .25 if i == 1 else .75
                    if i:
                        ids = [1, 0] if i == 1 else [1, 2]
                elif task == 'TN':
                    ids, weights = ([0, 1] if i == 1 else [2, 0]), [.625, .375]
                    wups = .25 if i == 1 else .5
                elif task == 'DB':
                    wups = .75 if stage == 'DB' else .25
                rows.append(dict(stage=stage, task=task, question_id=qid, phase='post', tau=None, split='val',
                                 answer=str(wups), wups=wups, expert_ids=ids, expert_weights=weights,
                                 ridge_weight=.75 if i >= 2 else .25))
    random.Random(41).shuffle(rows)  # Do not let positional joins succeed.
    return rows


def _analyze(rows, tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return r.analyze(path)


def test_pairs_topk_mass_on_expert_identity_and_excludes_singleton_margins(trajectory, tmp_path):
    result = _analyze(trajectory, tmp_path)
    first = result['adjacent_steps']['CW->TN']['pooled']
    assert first['top1_switches'] == 1
    assert first['old_top2_margin_bins'] == {}
    assert first['by_top1_change']['switched']['mean_old_top2_margin'] is None

    second = result['adjacent_steps']['TN->TC']
    cw = second['by_task']['CW']
    # Tied weights with a reversed logged winner switch top-1, but have identical mass.
    # Conversely the other pair retains its winner while moving .25 to a new expert.
    assert (cw['top1_switches'], cw['topk_support_changed'], cw['topk_weights_changed']) == (1, 1, 1)
    assert cw['mean_routing_tv'] == .125
    assert cw['mean_weight_shift_by_expert'] == {'0': -.125, '1': 0, '2': .125}
    assert cw['top1_transitions']['0->1']['old_better'] == 1
    assert cw['top1_transitions']['1->1']['new_better'] == 1
    assert (cw['positive_wups_pp'], cw['negative_wups_pp'], cw['net_wups_pp']) == (25, -25, 0)
    assert cw['mean_abs_ridge_weight_shift'] == .5

    pooled = second['pooled']
    assert (pooled['pairs'], pooled['top1_switches'], pooled['answer_changed']) == (3, 2, 3)
    assert pooled['by_top1_change']['switched']['mean_old_top2_margin'] == .125
    assert pooled['old_top2_margin_bins'] == {
        '[0,0.25)': {'pairs': 1, 'switches': 1, 'switch_rate': 1.},
        '[0.25,0.5)': {'pairs': 1, 'switches': 1, 'switch_rate': 1.},
        '[0.5,0.75)': {'pairs': 1, 'switches': 0, 'switch_rate': 0.},
    }
    assert pooled['mean_routing_tv'] == pytest.approx((.25 + .625) / 3)
    adjacent = result['adjacent_all']
    assert adjacent['pooled']['pairs'] == 35
    assert adjacent['by_task']['CW']['pairs'] == 14
    assert 'CH' not in adjacent['by_task']  # No post-CH transition exists.


def test_endpoint_gain_loss_decomposition_and_hindsight_oracle(trajectory, tmp_path):
    result = _analyze(trajectory, tmp_path)
    metrics = result['metrics']
    assert metrics == pytest.approx(dict(AP8=46.875, AP7_minus_DB=50, max_Forget=50 / 7,
                                         BWT=-12.5 / 7, acquisition=48.4375))
    endpoints = result['acquisition_to_final']
    cw, ch = endpoints['by_task']['CW'], endpoints['by_task']['CH']
    assert (cw['old_better'], cw['new_better'], cw['tied'], cw['oracle_wups_pct']) == (1, 1, 0, 75)
    assert (ch['tied'], ch['net_wups_pp']) == (1, 0)
    assert endpoints['pooled']['oracle_wups_pct'] == pytest.approx(100 * 5.25 / 9)
    assert endpoints['macro_all_8'] == pytest.approx(dict(old_wups_pct=metrics['acquisition'],
                                                          new_wups_pct=metrics['AP8'], positive_wups_pp=62.5 / 8,
                                                          negative_wups_pp=-75 / 8, net_wups_pp=-12.5 / 8,
                                                          oracle_wups_pct=56.25))


@pytest.mark.parametrize('fault,error', [
    ('missing', 'population'), ('replacement', 'population'), ('extra', 'population'), ('duplicate', 'duplicate'),
    ('future', 'Unexpected prediction cell'), ('pre', 'Unexpected prediction cell'), ('tau', 'Unexpected prediction cell'),
    ('split', 'native val'), ('invalid_score', 'native val'), ('ids', 'Invalid adaptive route'),
    ('sum', 'Invalid adaptive route'), ('unranked', 'Unranked'),
])
def test_rejects_incomplete_or_invalid_intermediate_cell(trajectory, tmp_path, fault, error):
    row = next(r for r in trajectory if (r['stage'], r['question_id']) == ('TN', 'CW-1'))
    if fault == 'missing':
        trajectory.remove(row)
    elif fault == 'replacement':
        row['question_id'] = 'not-native'
    elif fault in ('extra', 'duplicate'):
        trajectory.append(dict(row, question_id='not-native') if fault == 'extra' else row)
    else:
        row.update({'future': {'task': 'TC'}, 'pre': {'phase': 'pre_refit'}, 'tau': {'tau': .5},
                    'split': {'split': 'test'}, 'invalid_score': {'wups': 1.1}, 'ids': {'expert_ids': [1, 1]},
                    'sum': {'expert_weights': [.75, .5]}, 'unranked': {'expert_weights': [.25, .75]}}[fault])
    with pytest.raises(ValueError, match=error):
        _analyze(trajectory, tmp_path)
