import torch

from scripts.stage0_come.gain_study import _credits, _decide, _routes


def test_repeated_question_with_distinct_training_annotations():
    answers = ['dog', 'dog', 'cat', 'dog']
    assert _credits(answers, str.__eq__, 'dog') == [True, True, False, True]
    assert _credits(answers, str.__eq__, 'cat') == [False, False, True, False]


def test_locked_gain_veto_and_route_correspondence():
    features = torch.zeros(2, 2816)
    prob = torch.tensor([[.1, .3, .6], [.6, .3, .1]])
    weight = torch.zeros(2843, 3, dtype=torch.float64)
    weight[-1] = torch.tensor([.1, .15, .25])
    _, choices = _decide(features, prob, weight, torch.tensor([0., 0., 1.]))
    assert choices.tolist() == [[3, 0], [3, 3]]
    routes = _routes(prob)
    expected = [[0., 1/3, 2/3], [0., 0., 1.], [0., .5, .5], [0., 1., 0.]]
    for (ids, mass), dist in zip(routes, expected, strict=True):
        dense = torch.zeros_like(prob).scatter_(1, ids, mass)
        torch.testing.assert_close(dense, torch.tensor([dist, dist[::-1]]))
    single = torch.ones(2, 1)
    gains, choices = _decide(features, single, None, None)
    assert not gains.any() and choices.tolist() == [[0, 0], [0, 0]]
    (only,) = _routes(single)
    assert only[0].tolist() == [[0], [0]] and only[1].tolist() == [[1.], [1.]]
