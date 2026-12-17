"""CPU invariants for frozen experts and task-ID-free routing."""
import copy

import pytest
import torch
from torch import nn

from ours_core import ExpertBank, LoRABankLinear, RidgeRouter


def make_bank(base=None):
    model = copy.deepcopy(base) if base is not None else nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3))
    bank = ExpertBank()
    bank.attach(model, lambda name, module: True, rank=2, alpha=4)
    bank.register_module_bank("head", lambda index: nn.Linear(3, 2))
    return model, bank


def test_zero_delta_is_exactly_base():
    torch.manual_seed(1)
    base = nn.Linear(5, 3)
    projection = LoRABankLinear(base)
    x = torch.randn(9, 5)
    expected = base(x)
    projection.add_expert()
    projection.mode, projection.active = "single", 0
    assert torch.equal(expected, projection(x))


def test_expansion_permanently_freezes_previous_expert_and_module():
    torch.manual_seed(2)
    model, bank = make_bank()
    bank.add_expert()
    x = torch.randn(8, 5)
    optimizer = torch.optim.SGD(bank.trainable_parameters(), lr=0.1)
    bank.modules["head"][0](model(x)).square().sum().backward()
    optimizer.step()
    snapshots = {name: (projection.A[0].clone(), projection.B[0].clone())
                 for name, projection in bank.projections.items()}
    head = copy.deepcopy(bank.modules["head"][0].state_dict())
    bank.add_expert()
    optimizer = torch.optim.SGD(bank.trainable_parameters(), lr=0.1)
    before = [p.clone() for p in bank.trainable_parameters()]
    bank.modules["head"][1](model(x)).square().sum().backward()
    optimizer.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, bank.trainable_parameters()))
    for name, projection in bank.projections.items():
        for parameter, snapshot in zip((projection.A[0], projection.B[0]), snapshots[name]):
            assert torch.equal(parameter, snapshot)
            assert parameter.grad is None
            assert not parameter.requires_grad
        assert projection.base.weight.grad is None
    for name, parameter in bank.modules["head"][0].named_parameters():
        assert torch.equal(parameter, head[name])
        assert parameter.grad is None


def test_uniform_is_mean_of_individual_expert_outputs():
    torch.manual_seed(3)
    projection = LoRABankLinear(nn.Linear(5, 3), rank=2, alpha=4)
    for _ in range(3):
        projection.add_expert()
        with torch.no_grad():
            projection.B[-1].normal_()
    x = torch.randn(9, 5)
    outputs = []
    for index in range(3):
        projection.mode, projection.active = "single", index
        outputs.append(projection(x))
    projection.mode = "uniform"
    assert torch.allclose(projection(x), torch.stack(outputs).mean(0), atol=1e-6)


def clusters():
    generator = torch.Generator().manual_seed(4)
    centers = torch.randn(3, 32, generator=generator) * 5
    return [center + torch.randn(64, 32, generator=generator) * 0.1 for center in centers]


def test_router_clusters_prefix_sweep_and_round_trip():
    features = clusters()
    router = RidgeRouter(32, memory_per_task=32)
    for task, values in enumerate(features):
        router.observe(values, task, seed=100 + task)
    for limit in (None, 8):
        router.fit(3, "cpu", per_task_limit=limit)
        for task, values in enumerate(features):
            assert torch.equal(router.predict(values), torch.full((64,), task))
    router.fit(3, "cpu")
    restored = RidgeRouter.from_state_dict(router.state_dict())
    assert torch.equal(router.predict(torch.cat(features)), restored.predict(torch.cat(features)))
    assert router.memory_bytes() == 3 * (32 * 32 * 4 + 8)


def test_bank_strict_reload_preserves_outputs_and_rejects_missing_keys():
    torch.manual_seed(5)
    base = nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3))
    model, bank = make_bank(base)
    for _ in range(2):
        bank.add_expert()
        with torch.no_grad():
            for projection in bank.projections.values():
                projection.B[-1].normal_()
    state = bank.bank_state_dict()
    restored_model, restored = make_bank(base)
    restored.load_bank_state_dict(state, strict=True)
    x = torch.randn(8, 5)
    for expert in range(2):
        bank.set_active(expert)
        restored.set_active(expert)
        assert torch.equal(model(x), restored_model(x))
        assert torch.equal(bank.modules["head"][expert](model(x)),
                           restored.modules["head"][expert](restored_model(x)))
    bad = copy.deepcopy(state)
    del bad["projections"]["0"]["state"]["A.0"]
    with pytest.raises(RuntimeError):
        restored.load_bank_state_dict(bad, strict=True)


def test_image_only_routing_ignores_question_features():
    features = clusters()
    router = RidgeRouter(32, 32, modality="image",
                         modality_slices={"image": (0, 16), "question": (16, 32)})
    for task, values in enumerate(features):
        router.observe(values, task, seed=task)
    router.fit(3, "cpu")
    original = torch.cat(features)
    changed = original.clone()
    changed[:, 16:] = torch.randn_like(changed[:, 16:]) * 10000
    assert torch.equal(router.predict(original), router.predict(changed))


@pytest.mark.parametrize("values", [torch.zeros(2, 31), torch.full((2, 32), float("nan"))])
def test_router_rejects_invalid_features(values):
    with pytest.raises(ValueError):
        RidgeRouter(32, 8).observe(values, 0, seed=1)


def test_protocol_metrics_keep_forgetting_definitions_distinct():
    from ours_core.metrics import ap_af_diag, ap_forget_bwt_max, ap_map_bwt, mif

    matrix = {"a": {"a": 80.0}, "b": {"a": 90.0, "b": 70.0},
              "c": {"a": 60.0, "b": 50.0, "c": 100.0}}
    tasks = ["a", "b", "c"]
    assert ap_forget_bwt_max(matrix, tasks) == pytest.approx(
        {"AP": 70.0, "Forget": 25.0, "BWT": -20.0})
    assert ap_af_diag(matrix, tasks) == pytest.approx({"AP": 70.0, "AF": 20.0})
    assert ap_map_bwt(matrix, tasks) == pytest.approx(
        {"AP": 70.0, "MAP": 230.0 / 3, "BWT": -20.0})
    assert mif({"large": 0.9, "small": 0.1}) == pytest.approx(0.5)
    del matrix["c"]["b"]
    with pytest.raises(ValueError):
        ap_af_diag(matrix, tasks)


def test_sema_preserves_micro_totals_separately_from_task_macro():
    from ours_core.metrics import sema_curves

    curves = sema_curves([{"total": 80.0, "00-09": 80.0},
                          {"total": 90.0, "00-09": 100.0, "10-19": 0.0}])
    assert curves == {
        "micro_curve": [80.0, 90.0], "micro_final": 90.0, "micro_average": 85.0,
        "task_macro_curve": [80.0, 50.0], "task_macro_final": 50.0,
        "task_macro_average": 65.0}
