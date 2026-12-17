"""Prepare immutable CL4VQA forward/reverse development jobs without training.

Full manifests differ from the source only in task order. Smoke jobs use a
small real-data prefix and omit held-out evaluation rows. Asset/image checking
and launch preflight are separate; writing these files does not certify GPU
readiness. Job dictionaries are consumed by scripts/readout_array.py unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FORWARD_ORDER = (
    "recognition", "location", "judge", "commonsense", "count",
    "action", "color", "type", "subcategory", "causal",
)
REVERSE_ORDER = tuple(reversed(FORWARD_ORDER))
SEEDS = (211, 223, 227)
METHODS = ("expand", "shared_lora", "capacity_matched", "replay_lora")
SPLITS = ("train", "validation", "eval")


def validate_manifest(manifest):
    """Reject incompatible task sets/splits and malformed VQA references."""
    if not isinstance(manifest, dict) or manifest.get("protocol") != "cl4vqa":
        raise ValueError("Manifest protocol must be cl4vqa")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        raise ValueError("Manifest tasks must be a list of task objects")
    names = [task.get("name") for task in tasks]
    if not all(isinstance(name, str) for name in names):
        raise ValueError("Every task must have a string name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    missing = sorted(set(FORWARD_ORDER) - set(names))
    unexpected = sorted(set(names) - set(FORWARD_ORDER))
    if duplicates or missing or unexpected:
        raise ValueError(
            f"Expected exactly the ten official CL4VQA tasks: duplicate={duplicates}, "
            f"missing={missing}, unexpected={unexpected}"
        )
    for task in tasks:
        name = task["name"]
        if not isinstance(task.get("metric"), str):
            raise ValueError(f"{name}: metric must be a string")
        for split in SPLITS:
            if split == "eval" and split not in task:
                continue
            rows = task.get(split)
            if not isinstance(rows, list) or (split != "eval" and not rows):
                raise ValueError(f"{name}/{split}: expected a {'nonempty ' if split != 'eval' else ''}list")
            for index, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError(f"{name}/{split}/{index}: expected a row object")
                if "answers" in row or task["metric"] == "textvqa":
                    answers = row.get("answers")
                    if (not isinstance(answers, list) or len(answers) != 10
                            or not all(isinstance(answer, str) for answer in answers)):
                        raise ValueError(f"{name}/{split}/{index}: VQA references require ten answer strings")


def reordered_manifest(manifest, order):
    by_name = {task["name"]: task for task in manifest["tasks"]}
    return {**manifest, "tasks": [by_name[name] for name in order]}


def smoke_manifest(forward):
    tasks = []
    for task in forward["tasks"][:2]:
        smoke_task = {key: value for key, value in task.items() if key != "eval"}
        smoke_task.update(train=task["train"][:16], validation=task["validation"][:8])
        tasks.append(smoke_task)
    return {**forward, "tasks": tasks}


def make_job(runtime_root, assets, image_root, order, method, seed, *, smoke=False):
    capacity = method == "capacity_matched"
    stage = "smoke" if smoke else "development"
    return {
        "manifest": str(runtime_root / ("smoke.json" if smoke else f"{order}.json")),
        "assets": str(assets),
        "image_root": str(image_root),
        "output": str(runtime_root / stage / f"{order}_{method}_seed{seed}"),
        "method": "shared_lora" if capacity else method,
        "eval_split": "validation",
        "seed": seed,
        "task_seed_mode": "name",
        "lr": 3e-4,
        "epochs": 1 if smoke else 5,
        "rank": 80 if capacity else 8,
        "alpha": 160 if capacity else 16,
        "batch_size": 16,
        "micro_batch_size": 8,
        "image_size": 224,
        "router_modality": "joint",
        "router_text": "raw",
        "router_memory": 128,
        "router_ridge": 1.0,
        "replay_per_task": 64,
        "growth_margin": 0.5,
        "probe_size": 128,
        "task_limit": 0,
        "oracle_diagnostic": False,
    }


def counts(manifest):
    return {
        task["name"]: {split: len(task.get(split, [])) for split in SPLITS}
        for task in manifest["tasks"]
    }


def schema_info(manifest):
    metrics = {task["name"]: task["metric"] for task in manifest["tasks"]}
    return {
        "protocol": manifest["protocol"],
        "manifest_fields": sorted(manifest),
        "task_fields": sorted({key for task in manifest["tasks"] for key in task}),
        "row_fields": {
            split: sorted({key for task in manifest["tasks"] for row in task.get(split, []) for key in row})
            for split in SPLITS
        },
        "metrics_by_task": metrics,
        "scorer_label": (
            "CL-MoE case-insensitive exact match (EM), not official VQA consensus"
            if set(metrics.values()) == {"clmoe_exact"} else "Manifest-declared metrics (unchanged)"
        ),
        "vqa_reference_field": "answers",
        "vqa_reference_validation": "Exactly ten strings when present or required by textvqa",
    }


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def prepare(args):
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing existing output path: {output}")
    output = output.resolve()
    source = args.manifest.expanduser().resolve()
    source_bytes = source.read_bytes()
    manifest = json.loads(source_bytes)
    validate_manifest(manifest)
    runtime_root = args.runtime_root.expanduser().absolute() if args.runtime_root is not None else output
    assets = args.assets.expanduser()
    image_root = args.image_root.expanduser()
    forward = reordered_manifest(manifest, FORWARD_ORDER)
    reverse = reordered_manifest(manifest, REVERSE_ORDER)
    smoke = smoke_manifest(forward)
    development_jobs = [
        make_job(runtime_root, assets, image_root, order, method, seed)
        for order in ("forward", "reverse") for method in METHODS for seed in SEEDS
    ]
    smoke_jobs = [
        make_job(runtime_root, assets, image_root, "forward", method, 211, smoke=True)
        for method in ("expand", "shared_lora")
    ]
    artifacts = {
        "forward.json": forward,
        "reverse.json": reverse,
        "smoke.json": smoke,
        "development_jobs.json": development_jobs,
        "smoke_jobs.json": smoke_jobs,
    }
    encoded = {name: json_bytes(value) for name, value in artifacts.items()}
    setup = {
        "schema_version": 1,
        "source": {"path": str(source), "sha256": hashlib.sha256(source_bytes).hexdigest()},
        "generated_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in encoded.items()},
        "paths": {
            "output": str(output), "runtime_root": str(runtime_root),
            "assets": str(assets), "image_root": str(image_root),
            "generated": {
                name: {"local": str(output / name), "runtime": str(runtime_root / name)}
                for name in (*artifacts, "setup.json")
            },
            "run_outputs": [job["output"] for job in development_jobs + smoke_jobs],
        },
        "orders": {"forward": list(FORWARD_ORDER), "reverse": list(REVERSE_ORDER)},
        "counts": {
            "source": counts(manifest), "forward": counts(forward),
            "reverse": counts(reverse), "smoke": counts(smoke),
            "development_jobs": len(development_jobs), "smoke_jobs": len(smoke_jobs),
        },
        "manifest_schema": schema_info(manifest),
        "evaluation": {"split": "validation", "test_evaluation": False},
        "preservation": "Full manifests change only task order; all rows and metadata are retained",
        "smoke_selection": {
            "tasks": list(FORWARD_ORDER[:2]), "train_prefix": 16, "validation_prefix": 8,
            "eval_omitted": True,
            "metadata": "Inherited source metadata describes the source; actual subset counts are above",
        },
        "methods": {
            method: {"runner_method": "shared_lora" if method == "capacity_matched" else method,
                     "rank": 80 if method == "capacity_matched" else 8,
                     "alpha": 160 if method == "capacity_matched" else 16}
            for method in METHODS
        },
        "readiness": "Preparation only; assets, images, environment and GPU launch require separate preflight",
    }
    # Exclusive creation protects historical directories, including a competing writer.
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in encoded.items():
        (output / name).write_bytes(raw)
    (output / "setup.json").write_bytes(json_bytes(setup))
    return setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "assets", "image-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path,
                        help="Remote experiment directory for generated manifest/run paths (default: resolved output)")
    args = parser.parse_args()
    try:
        setup = prepare(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"output": setup["paths"]["output"],
                      "development_jobs": setup["counts"]["development_jobs"],
                      "smoke_jobs": setup["counts"]["smoke_jobs"]}))


if __name__ == "__main__":
    main()
