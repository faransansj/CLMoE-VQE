import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import prepare_task_order_experiments as preparation


@pytest.fixture
def manifest():
    tasks = []
    for name in preparation.FORWARD_ORDER:
        task = {"name": name, "metric": "clmoe_exact", "selection": {"original": name}}
        for split, count in (("train", 20), ("validation", 10), ("eval", 12)):
            task[split] = [
                {"id": f"{name}/{split}/{index}", "image": f"{name}-{index}.jpg",
                 "question": "무엇?", "answer": f"Answer {index}",
                 "source_question_id": str(index), "image_sha256": "source-image-hash",
                 "extra": {"nested": [name, split, index]}}
                for index in range(count)
            ]
        tasks.append(task)
    # Source order is deliberately neither target order.
    return {"protocol": "cl4vqa", "image_root": "/historical/images",
            "sources": {"untouched": {"sha256": "historical-source-hash"}},
            "unknown_metadata": {"retain": [1, "two", None]},
            "tasks": tasks[3:] + tasks[:3]}


def arguments(tmp_path, manifest, runtime_root=None):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return SimpleNamespace(manifest=source, assets=Path("/remote/models/blip"),
                           image_root=Path("/remote/images"), output=tmp_path / "new",
                           runtime_root=runtime_root)


def load(path):
    return json.loads(path.read_bytes())


def test_full_manifests_preserve_every_row_metadata_and_source(tmp_path, manifest):
    # Valid optional consensus references must survive without replacing the scorer.
    manifest["tasks"][0]["eval"][0]["answers"] = ["yes"] * 7 + ["no"] * 3
    original = copy.deepcopy(manifest)
    args = arguments(tmp_path, manifest)
    source_bytes = args.manifest.read_bytes()
    preparation.prepare(args)
    assert manifest == original
    assert args.manifest.read_bytes() == source_bytes
    for filename, order in (("forward.json", preparation.FORWARD_ORDER),
                            ("reverse.json", preparation.REVERSE_ORDER)):
        generated = load(args.output / filename)
        assert [task["name"] for task in generated["tasks"]] == list(order)
        assert {key: value for key, value in generated.items() if key != "tasks"} == {
            key: value for key, value in original.items() if key != "tasks"
        }
        assert {task["name"]: task for task in generated["tasks"]} == {
            task["name"]: task for task in original["tasks"]
        }


@pytest.mark.parametrize("problem", ["duplicate", "missing", "unexpected"])
def test_rejects_nonofficial_task_sets_without_output(tmp_path, manifest, problem):
    if problem == "duplicate":
        manifest["tasks"][-1]["name"] = manifest["tasks"][0]["name"]
    elif problem == "missing":
        manifest["tasks"].pop()
    else:
        manifest["tasks"][-1]["name"] = "invented-task"
    args = arguments(tmp_path, manifest)
    source_bytes = args.manifest.read_bytes()
    with pytest.raises(ValueError, match=problem):
        preparation.prepare(args)
    assert not args.output.exists()
    assert args.manifest.read_bytes() == source_bytes


def test_rejects_other_protocol_without_output(tmp_path, manifest):
    manifest["protocol"] = "vqa_stream"
    args = arguments(tmp_path, manifest)
    with pytest.raises(ValueError, match="protocol must be cl4vqa"):
        preparation.prepare(args)
    assert not args.output.exists()


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("rows", [None, [], "not rows"])
def test_requires_nonempty_development_splits(tmp_path, manifest, split, rows):
    if rows is None:
        del manifest["tasks"][0][split]
    else:
        manifest["tasks"][0][split] = rows
    args = arguments(tmp_path, manifest)
    with pytest.raises(ValueError, match=f"/{split}: expected a nonempty list"):
        preparation.prepare(args)
    assert not args.output.exists()


@pytest.mark.parametrize("split", preparation.SPLITS)
@pytest.mark.parametrize("answers", [[], ["yes"] * 9, ["yes"] * 11, ["yes"] * 9 + [1], "yes", None])
def test_rejects_invalid_vqa_references_in_all_preserved_splits(tmp_path, manifest, split, answers):
    manifest["tasks"][0][split][0]["answers"] = answers
    args = arguments(tmp_path, manifest)
    with pytest.raises(ValueError, match="ten answer strings"):
        preparation.prepare(args)
    assert not args.output.exists()


def test_requires_references_when_metric_uses_them(tmp_path, manifest):
    manifest["tasks"][0]["metric"] = "textvqa"
    args = arguments(tmp_path, manifest)
    with pytest.raises(ValueError, match="ten answer strings"):
        preparation.prepare(args)
    assert not args.output.exists()


@pytest.mark.parametrize("existing", ["empty_directory", "historical_directory", "file", "dangling_symlink"])
def test_refuses_existing_output_without_overwriting_history(tmp_path, manifest, existing):
    args = arguments(tmp_path, manifest)
    protected = None
    if existing in ("empty_directory", "historical_directory"):
        args.output.mkdir()
        if existing == "historical_directory":
            protected = args.output / "forward.json"
            protected.write_bytes(b"historical experiment bytes")
    elif existing == "file":
        protected = args.output
        protected.write_bytes(b"historical experiment bytes")
    else:
        args.output.symlink_to(tmp_path / "missing-target", target_is_directory=True)
    with pytest.raises(FileExistsError, match="Refusing existing output"):
        preparation.prepare(args)
    if protected is not None:
        assert protected.read_bytes() == b"historical experiment bytes"
    if existing.endswith("directory"):
        assert set(args.output.iterdir()) == ({protected} if protected else set())
    if existing == "dangling_symlink":
        assert args.output.is_symlink()
        assert not args.output.exists()


def test_smoke_is_real_prefix_and_never_contains_test_rows(tmp_path, manifest):
    args = arguments(tmp_path, manifest)
    preparation.prepare(args)
    smoke = load(args.output / "smoke.json")
    source_tasks = {task["name"]: task for task in manifest["tasks"]}
    assert [task["name"] for task in smoke["tasks"]] == list(preparation.FORWARD_ORDER[:2])
    for task in smoke["tasks"]:
        source_task = source_tasks[task["name"]]
        assert task["train"] == source_task["train"][:16]
        assert task["validation"] == source_task["validation"][:8]
        assert "eval" not in task
    jobs = load(args.output / "smoke_jobs.json")
    assert {job["method"] for job in jobs} == {"expand", "shared_lora"}
    assert len(jobs) == 2
    for job in jobs:
        assert job["manifest"] == str(args.output / "smoke.json")
        assert (job["seed"], job["epochs"], job["rank"], job["alpha"]) == (211, 1, 8, 16)
        assert job["eval_split"] == "validation"
        assert job["task_seed_mode"] == "name"


def test_jobs_are_complete_paired_development_grid_with_runtime_paths(tmp_path, manifest):
    runtime = Path("/remote/new-experiment")
    args = arguments(tmp_path, manifest, runtime)
    preparation.prepare(args)
    jobs = load(args.output / "development_jobs.json")
    assert len(jobs) == 24
    expected = {(order, method, seed) for order in ("forward", "reverse")
                for method in preparation.METHODS for seed in (211, 223, 227)}
    observed = set()
    for job in jobs:
        order = Path(job["manifest"]).stem
        method = "capacity_matched" if job["rank"] == 80 else job["method"]
        observed.add((order, method, job["seed"]))
        assert job["manifest"] == str(runtime / f"{order}.json")
        assert job["output"] == str(runtime / "development" / f"{order}_{method}_seed{job['seed']}")
        assert job["assets"] == str(args.assets)
        assert job["image_root"] == str(args.image_root)
        assert job["method"] == ("shared_lora" if method == "capacity_matched" else method)
        assert (job["rank"], job["alpha"]) == ((80, 160) if method == "capacity_matched" else (8, 16))
        assert {key: job[key] for key in ("eval_split", "task_seed_mode", "lr", "epochs", "batch_size",
                                        "micro_batch_size", "router_memory", "router_ridge", "replay_per_task")} == {
            "eval_split": "validation", "task_seed_mode": "name", "lr": 3e-4, "epochs": 5,
            "batch_size": 16, "micro_batch_size": 8, "router_memory": 128,
            "router_ridge": 1.0, "replay_per_task": 64,
        }
    assert observed == expected
    assert len({job["output"] for job in jobs}) == len(jobs)


def test_setup_hashes_counts_and_schema_describe_written_artifacts(tmp_path, manifest):
    args = arguments(tmp_path, manifest)
    preparation.prepare(args)
    setup = load(args.output / "setup.json")
    assert setup["source"] == {"path": str(args.manifest.resolve()),
                               "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    assert set(setup["generated_sha256"]) == {
        "forward.json", "reverse.json", "smoke.json", "development_jobs.json", "smoke_jobs.json",
    }
    for filename, digest in setup["generated_sha256"].items():
        assert digest == hashlib.sha256((args.output / filename).read_bytes()).hexdigest()
    assert setup["paths"]["runtime_root"] == str(args.output.resolve())
    assert setup["counts"]["forward"] == setup["counts"]["reverse"] == setup["counts"]["source"]
    assert setup["counts"]["smoke"] == {
        name: {"train": 16, "validation": 8, "eval": 0} for name in preparation.FORWARD_ORDER[:2]
    }
    assert setup["counts"]["development_jobs"] == 24
    assert setup["counts"]["smoke_jobs"] == 2
    assert setup["evaluation"] == {"split": "validation", "test_evaluation": False}
    assert "not official VQA consensus" in setup["manifest_schema"]["scorer_label"]
    assert set(setup["manifest_schema"]["metrics_by_task"].values()) == {"clmoe_exact"}
    assert "answers" not in setup["manifest_schema"]["row_fields"]["validation"]


def test_cli_generates_bundle_and_rejects_repeat(tmp_path, manifest, monkeypatch, capsys):
    args = arguments(tmp_path, manifest)
    monkeypatch.setattr("sys.argv", ["prepare_task_order_experiments", "--manifest", str(args.manifest),
                                    "--assets", str(args.assets), "--image-root", str(args.image_root),
                                    "--output", str(args.output), "--runtime-root", "/remote/experiment"])
    preparation.main()
    assert json.loads(capsys.readouterr().out)["development_jobs"] == 24
    setup_bytes = (args.output / "setup.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        preparation.main()
    assert error.value.code == 2
    assert "Refusing existing output" in capsys.readouterr().err
    assert (args.output / "setup.json").read_bytes() == setup_bytes
