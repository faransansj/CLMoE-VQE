from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ours_core.come_lora import CoMEBank, ResidualLoRALinear
from ours_vlt5.src.come_trainer import GroupMean
from ours_vlt5.src.expansion_study import select_and_expand
from scripts.stage0_come.expansion_study import SINGLES, _check_selection, choose, router_mode


class _Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = ResidualLoRALinear(nn.Linear(1, 1, bias=False), 1, 1)
        self.bank = CoMEBank(self, 'S0-1', {'lm_head': self.projection}, nn.ModuleDict({'vision': nn.Linear(1, 1)}))
        self.visuals = self.bank.modules

    def encoder(self, **kwargs):
        return self.visuals['vision'][self.bank.active].weight.flatten()

    def forward(self, encoder_outputs, labels, **kwargs):
        error = (encoder_outputs - labels).square()
        return {'loss': error}


def test_full_partition_selects_earlier_endpoint_and_restores_deployed_means():
    model = _Selector()
    bank = model.bank
    endpoints = []
    with torch.no_grad():
        for index in (0, 1):
            bank.add_expert()
            mean = GroupMean()
            for j in range(5):
                for p in bank.trainable_parameters():
                    p.fill_(j + 10 * index)
                mean.include(model)
            mean.install(model, keep_endpoint=True)
            endpoints.append(mean.warm)
    # Two batches: the small final one favors the latest expert, but the complete stream favors the first.
    def loader(_):
        for ids, target in ((['v_0', 'v_1'], 4), (['v_2'], 14)):
            yield dict(input_ids=torch.ones(len(ids), 1), target_ids=torch.tensor([[target, -100]] * len(ids)),
                       boxes=torch.ones(1), vis_feats=torch.ones(1), question_ids=ids)
    train = SimpleNamespace(data=[dict(video='v', qid=i) for i in range(3)])
    trainer = SimpleNamespace(model=model, bank=bank, device=torch.device('cpu'), stream=SimpleNamespace(loader=loader))
    selection = select_and_expand(trainer, train, endpoints)
    assert selection['source'] == 0
    assert selection['mean_nll'] == pytest.approx([100 / 3, 200 / 3])
    for i, expected in enumerate((2, 12, 4)):
        for p in (model.projection.A[i], model.projection.B[i], model.visuals['vision'][i].weight):
            assert p.item() == expected and p.requires_grad == (i == 2)
    with pytest.raises(ValueError):
        bank.add_expert(source=3)


def test_ties_use_earliest_expert_and_partial_training_is_rejected():
    row = dict(mean_nll=[.3, .2, .2], source=1, questions=101)
    _check_selection(row, 3, 101)
    with pytest.raises(ValueError):
        _check_selection(dict(row, source=2), 3, 101)
    with pytest.raises(ValueError):
        _check_selection(row, 3, 102)


@pytest.mark.parametrize('selected', [(), ('S0-24',), ('S0-23', 'S0-26'), ('S0-24', 'S0-25'), SINGLES[:3], SINGLES])
def test_only_validated_components_unless_user_requested_exploratory_fallback(selected):
    parts = choose({arm: arm in selected for arm in SINGLES})
    assert parts == (selected if len(selected) >= 2 else SINGLES)
    if len(selected) < 2 or selected == ('S0-23', 'S0-26'):
        assert router_mode(parts) == 'both'
    if selected == ('S0-24', 'S0-25'):
        assert router_mode(parts) is None
