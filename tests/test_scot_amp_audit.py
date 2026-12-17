import json

import pytest
import torch

from scripts.sclab3.scot_amp_audit import ProbeStop, install_audit


pytestmark = pytest.mark.skipif(
    not hasattr(torch.amp, "GradScaler"), reason="Real CPU GradScaler requires newer PyTorch"
)


def step(model, optimizer, scaler):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.float16):
        prediction = model(torch.ones(1, 1))
        loss = prediction.float().square().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    scaler.step(optimizer)
    scaler.update()


def model_and_optimizer():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def test_audit_distinguishes_real_skipped_steps_from_parameter_updates(tmp_path):
    model, optimizer = model_and_optimizer()
    event_path = tmp_path / "events.jsonl"
    original_update = torch.amp.GradScaler.update
    with install_audit(torch, event_path, scaler_class=torch.amp.GradScaler) as audit:
        scaler = audit.scaler_class("cpu")
        step(model, optimizer, scaler)
        step(model, optimizer, scaler)
        assert model.weight.item() == 1.0
        step(model, optimizer, scaler)
        assert model.weight.item() == pytest.approx(0.8, abs=0.0001)
    assert torch.amp.GradScaler.update is original_update
    summary = audit.summary(native_completed=True)
    assert summary["amp_attempts"] == 3
    assert summary["optimizer_steps"] == 1
    assert summary["skipped_steps"] == 2
    assert summary["nonfinite_gradient_attempts"] == 2
    assert summary["native_completed"] is True
    attempts = [json.loads(line) for line in event_path.read_text().splitlines()]
    attempts = [event for event in attempts if event.get("event") == "amp_attempt"]
    assert [event["optimizer_called"] for event in attempts] == [False, False, True]


def test_probe_stop_is_not_native_completion_and_restores_instrumentation(tmp_path):
    model, optimizer = model_and_optimizer()
    original_update = torch.amp.GradScaler.update
    with pytest.raises(ProbeStop):
        with install_audit(torch, tmp_path / "probe.jsonl", max_amp_steps=2,
                           scaler_class=torch.amp.GradScaler) as audit:
            scaler = audit.scaler_class("cpu")
            step(model, optimizer, scaler)
            step(model, optimizer, scaler)
    summary = audit.summary(native_completed=False)
    assert summary["probe_only"] is True
    assert summary["native_completed"] is False
    assert summary["amp_attempts"] == 2
    assert summary["optimizer_steps"] == 0
    assert model.weight.item() == 1.0
    assert torch.amp.GradScaler.update is original_update
