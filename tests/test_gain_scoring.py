import hashlib
import json

import pytest

from scripts.stage0_come import gain_scoring as g


def _dump(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


@pytest.fixture
def panel(tmp_path, monkeypatch):
    pop = {t: [t + '-0'] for t in g.s.TASKS}
    pop['CW'].append('CW-1')
    monkeypatch.setattr(g.s, '_population', lambda: {t: set(qs) for t, qs in pop.items()})
    traces = {a: [] for a in (g.BASE, *g.ARMS)}
    actions = []
    for i, stage in enumerate(g.s.TASKS):
        for task in g.s.TASKS[:i + 1]:
            for q in pop[task]:
                key = dict(stage=stage, task=task, question_id=q)
                base = dict(**key, split='val', phase='post', tau=None, wups=.5, answer='base',
                            expert_ids=[0, 1] if i else [0], expert_weights=[.75, .25] if i else [1.], ridge_weight=.3)
                scores = [.5, .5, .5, .5]
                answers = ['base'] * 4
                choices = [0, 0]
                gain = budget = base
                if stage == 'CH' and task == 'CW':
                    scores = [.5, .75, 1., 0. if q.endswith('0') else .75]
                    answers = ['base', 'first', 'equal', 'second']
                    choices = [3, 0 if q.endswith('0') else 3]
                    gain = dict(base, wups=scores[3], answer='second', expert_ids=[1, 0], expert_weights=[1., 0.])
                    budget = gain if choices[1] else base
                for arm, row in zip(traces, (base, gain, budget)):
                    traces[arm].append(row.copy())
                actions.append(dict(**key, answers=answers, choices=choices, scores=scores,
                                    gains=[0., 0., 0., .125 if choices[0] else 0.]))
    for arm, rows in traces.items():
        _dump(tmp_path / arm / 'predictions.jsonl', rows)
    _dump(tmp_path / 'actions.jsonl', actions)
    baseline = tmp_path / g.BASE
    monkeypatch.setattr(g, 'BASELINE_SHA256', hashlib.sha256((baseline / 'predictions.jsonl').read_bytes()).hexdigest())
    return tmp_path, baseline, traces, actions


def test_locked_negative_choice_not_replaced_by_hindsight_oracle(panel):
    root, baseline, _, _ = panel
    result = g.compare(root, baseline)
    json.dumps(result, allow_nan=False)
    assert result['sha256']['actions'] == hashlib.sha256((root / 'actions.jsonl').read_bytes()).hexdigest()
    cw = result['final']['gain']['by_task']['CW']
    assert (cw['improved'], cw['worsened'], cw['choices']['hard-second']) == (1, 1, 2)
    assert (cw['forecast_gain_pp'], cw['positive_wups_pp'], cw['negative_wups_pp'], cw['actual_gain_pp']) == (12.5, 12.5, -25, -12.5)
    assert result['final']['gain']['total']['negative_wups_pp'] == pytest.approx(-50 / 9)
    assert result['final']['gain-budget']['total']['choices']['original'] == 8
    oracle = result['final_matched_oracle']
    assert oracle['potential_macro_gain_pp'] == pytest.approx({'AP8': 50 / 8, 'AP7_minus_DB': 50 / 7})
    assert oracle['realized_macro_gain_pp']['gain']['AP8'] == pytest.approx(-12.5 / 8)
    assert result['budget_minus_gain']['AP8'] == pytest.approx(25 / 8)
    assert result['acquisition_to_final']['gain']['by_task']['CW']['negative_wups_pp'] == -25


@pytest.mark.parametrize('fault,expected', [('budget', 'only veto'), ('reorder', 'order'), ('truncated', 'shorter'),
                                           ('ids', 'path'), ('first', 'First stage'), ('answer', 'answer/WUPS'),
                                           ('scores', 'answer/WUPS'), ('weight', 'path'), ('hash', 'SHA256'),
                                           ('oracle', 'highest eligible')])
def test_rejects_plausible_but_unmatched_evidence(panel, monkeypatch, fault, expected):
    root, baseline, traces, actions = panel
    j = next(i for i, a in enumerate(actions) if a['choices'] == [3, 0])
    if fault == 'hash':
        monkeypatch.setattr(g, 'BASELINE_SHA256', '0' * 64)
    elif fault in ('budget', 'reorder', 'truncated', 'answer', 'scores', 'oracle'):
        if fault == 'oracle':
            actions[j]['gains'][1] = .25
        elif fault == 'budget':
            actions[j]['choices'][1] = 2
        elif fault == 'reorder':
            actions[1], actions[2] = actions[2], actions[1]
        elif fault == 'truncated':
            actions.pop()
        elif fault == 'answer':
            actions[j]['answers'][3] = 'different'
        else:
            actions[j]['scores'][3] = .125
        _dump(root / 'actions.jsonl', actions)
    else:
        rows = traces['gain']
        if fault == 'ids':
            rows[j]['expert_ids'] = [0, 1]  # Correct unordered support; wrong hard winner.
        elif fault == 'weight':
            rows[j]['expert_weights'] = [.9, .1]
        else:
            rows[0]['answer'] = 'different'
        _dump(root / 'gain' / 'predictions.jsonl', rows)
    with pytest.raises(ValueError, match=expected):
        g.compare(root, baseline)
