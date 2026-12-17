"""Exercise runner RNG wiring without pretrained assets or image decoding."""
import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from sema_vqa import readout_model, readout_run


@pytest.mark.parametrize("stream,stride", [
    ("initialization", 10007), ("shuffle", 1000), ("probe", 1), ("replay", 1), ("router", 1009),
])
def test_position_seeds_preserve_historical_formulas(stream, stride):
    for index in range(3):
        assert readout_run.task_seed(17, index, "task", stream=stream) == 17 + index * stride


def test_named_seed_streams_are_stable_and_distinct():
    streams = ("initialization", "shuffle", "probe", "replay", "router")
    seeds = set()
    for name in ("task_a", "task_b", "한글/질문"):
        for stream in streams:
            seed = readout_run.task_seed(17, 0, name, "name", stream=stream)
            assert seed == readout_run.task_seed(17, 9, name, "name", stream=stream)
            assert seed != readout_run.task_seed(18, 0, name, "name", stream=stream)
            assert 0 <= seed < 2 ** 63
            seeds.add(seed)
    assert len(seeds) == 3 * len(streams)


class TinyReadout(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.num_experts = 0
        self.initializations = {}
        self.batches = {}
        self.probes = {}

    def add_expert(self):
        self.initializations[self.task_name] = torch.randn(16)
        self.num_experts += 1
        return self.num_experts - 1

    def train_expert(self, expert):
        pass

    def loss(self, rows, image_root):
        self.batches.setdefault(self.task_name, []).extend((row["task"], row["id"]) for row in rows)
        return self.weight.square()

    def checkpoint_state(self):
        return {"initializations": self.initializations, "batches": self.batches, "probes": self.probes}

    def parameter_counts(self):
        return {"total": 1, "trainable": 1}


@pytest.fixture
def run_order(monkeypatch, tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "sources.json").write_text("{}")
    monkeypatch.setattr(readout_model, "ReadoutMoEVQA", TinyReadout)

    def features(model, rows, args):
        result = torch.zeros(len(rows), 1536)
        result[:, 0] = torch.tensor([row["id"] for row in rows])
        return result

    def evaluate(model, router, task, cache, args, path, forced_expert=None):
        if path.name.startswith("predictions_before_"):
            model.task_name = task["name"]
        return 0.5, {}, {}

    def competence(model, rows, args, expert):
        model.probes[model.task_name] = [row["id"] for row in rows]
        return 1.0

    monkeypatch.setattr(readout_run, "features", features)
    monkeypatch.setattr(readout_run, "evaluate", evaluate)
    monkeypatch.setattr(readout_run, "competence", competence)

    def run(order, method="expand", mode="name", output=None):
        manifest = tmp_path / ("-".join(order) + ".json")
        tasks = [{"name": name, "metric": "clmoe_exact",
                  "train": [{"id": i, "task": name} for i in range(24)],
                  "validation": [{"id": 0, "task": name}]} for name in order]
        manifest.write_text(json.dumps({"protocol": "seed-regression", "tasks": tasks}))
        output = output or tmp_path / (method + "-" + str(mode) + "-" + "-".join(order))
        argv = ["readout_run", "--manifest", str(manifest), "--assets", str(assets),
                "--image-root", str(tmp_path), "--output", str(output), "--method", method,
                "--epochs", "2", "--batch-size", "4", "--micro-batch-size", "4",
                "--router-memory", "5", "--probe-size", "5", "--replay-per-task", "6"]
        if mode is not None:
            argv.extend(["--task-seed-mode", mode])
        monkeypatch.setattr(sys, "argv", argv)
        readout_run.main()
        checkpoint = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        return checkpoint, events, output

    return run


def test_named_runner_matches_initialization_shuffle_probe_and_router_across_orders(run_order):
    forward, events, _ = run_order(["a", "b"])
    reverse, _, _ = run_order(["b", "a"])
    for name in ("a", "b"):
        assert torch.equal(forward["model"]["initializations"][name], reverse["model"]["initializations"][name])
        assert forward["model"]["batches"][name] == reverse["model"]["batches"][name]
        assert forward["model"]["probes"][name] == reverse["model"]["probes"][name]
    for index in range(2):
        assert torch.equal(forward["router"]["memory"][index][0], reverse["router"]["memory"][1 - index][0])
    assert not torch.equal(*forward["model"]["initializations"].values())
    assert forward["model"]["probes"]["a"] != forward["model"]["probes"]["b"]
    assert [row_id for _, row_id in forward["model"]["batches"]["a"]] != [
        row_id for _, row_id in forward["model"]["batches"]["b"]]
    assert not torch.equal(forward["router"]["memory"][0][0], forward["router"]["memory"][1][0])
    # Logging remains in sequence coordinates, never the hashed RNG seed.
    assert [(event["task"], event["name"]) for event in events if event["event"] == "task_start"] == [(0, "a"), (1, "b")]
    assert [event["task"] for event in events if event["event"] == "train"] == [0, 0, 1, 1]


def test_named_replay_subset_is_task_stable_not_order_stable(run_order):
    forward, _, _ = run_order(["a", "b"], method="replay_lora")
    reverse, _, _ = run_order(["b", "a"], method="replay_lora")
    selected = {}
    for name in ("a", "b"):
        selected[name] = [row["id"] for row in forward["replay"] if row["task"] == name]
        assert selected[name] == [row["id"] for row in reverse["replay"] if row["task"] == name]
    assert selected["a"] != selected["b"]
    assert len(forward["replay"]) == len(reverse["replay"]) == 12


def test_default_runner_keeps_position_sampling_and_rejects_mode_change(run_order):
    checkpoint, _, output = run_order(["a", "b"], mode=None)
    assert checkpoint["settings"]["task_seed_mode"] == "position"
    for index, name in enumerate(("a", "b")):
        assert checkpoint["model"]["probes"][name] == random.Random(17 + index).sample(list(range(24)), 5)
        generator = torch.Generator().manual_seed(17 + index * 10007)
        assert torch.equal(checkpoint["model"]["initializations"][name], torch.randn(16, generator=generator))
        expected = []
        for epoch in range(2):
            rows = list(range(24))
            random.Random(17 + index * 1000 + epoch).shuffle(rows)
            expected.extend(rows)
        assert [row_id for _, row_id in checkpoint["model"]["batches"][name]] == expected
        generator.manual_seed(17 + index * 1009)
        assert checkpoint["router"]["memory"][index][0][:, 0].tolist() == torch.randperm(24, generator=generator)[:5].tolist()
    with pytest.raises(ValueError, match="Refusing resume"):
        run_order(["a", "b"], mode="name", output=output)


def test_historical_settings_are_not_silently_resumed(run_order):
    checkpoint, _, output = run_order(["a", "b"], mode=None)
    old_settings = dict(checkpoint["settings"])
    del old_settings["task_seed_mode"]
    (output / "config.json").write_text(json.dumps(old_settings))
    with pytest.raises(ValueError, match="Refusing resume"):
        run_order(["a", "b"], mode=None, output=output)


def test_train_phase_legacy_call_keeps_historical_shuffle(tmp_path):
    model = TinyReadout()
    model.task_name = "a"
    args = SimpleNamespace(seed=17, lr=0.001, epochs=1, batch_size=4, micro_batch_size=4, image_root=tmp_path)
    rows = [{"id": i, "task": "a"} for i in range(12)]
    readout_run.train_phase(model, rows, [], args, tmp_path / "events.jsonl", 2)
    expected = list(range(12))
    random.Random(2017).shuffle(expected)
    assert [row_id for _, row_id in model.batches["a"]] == expected
