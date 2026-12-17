#!/usr/bin/env python3
"""Generate pinned Protocol D configs; never change native optimization budgets.

CPU: --native-source <5a45512 tree> --output <new directory> --runs-root <path>
The manifest is the shared runner/collector contract, including six eval-only
A20/V5 variants. Paths in generated configs are absolute and run-exclusive.
"""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "5a4551262d659c6d93dd6c50ff814e028554fbf3"
SETTINGS = {
    "C100": ("sema_cifar.json", "cifar100", 100, 10, "8ec934ce9d3137133421aaf5d45e7c75d92d41ad04bfb95f4e5c1b0d34592d6c"),
    "R5": ("sema_inr_5task.json", "imagenet-r", 200, 5, "285e7abfeb6b738cdce02fb49efbc341abda196dddd93ca5c70addf7b331c0df"),
    "R10": ("sema_inr_10task.json", "imagenet-r", 200, 10, "4ec74c1f1a7270006cc475012d20848e9e709825b2f67f07e47547a502e49242"),
    "R20": ("sema_inr_20tasks.json", "imagenet-r", 200, 20, "ff2704c6b1b3bd3a7be64069c85f277c9e4b5daba2ad00e42691a0a9b55124fd"),
    "A20": ("sema_ina.json", "imagenet-a", 200, 20, "7fe825213fcaade7fe10296a05451df9af30f96338e006749c6dcbcd308ce169"),
    "V5": ("sema_vtab.json", "vtab", 50, 5, "0296dba06395e5eb8270d51b43583734e7cec9b83f3666a2dd84858e0152a422"),
}
METHODS = {"ours": "OURS", "sema": "SEMA", "ft_adapter": "FTADAPTER"}
VARIANTS = ("oracle", "random", "uniform")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_json(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(), parse_constant=reject)


def save_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def specifications():
    result = []
    def add(method, setting, seed, scope="main"):
        origin = {"R50": "R20", "A50": "A20"}.get(setting, setting)
        filename, asset, classes, tasks, digest = SETTINGS[origin]
        if scope == "smoke":
            run_id, tasks = f"D-SMOKE-{METHODS[method]}-C100-s1993", 2
        else:
            marker = "IN21K-" if scope == "in21k" else ""
            run_id = f"D-{METHODS[method]}-{marker}{setting}-s{seed}"
            if setting in ("R50", "A50"):
                tasks = 50
        result.append({"run_id": run_id, "method": method, "setting": setting,
                       "seed": seed, "scope": scope, "tasks": tasks, "classes": classes,
                       "dataset_asset": asset, "native_config": "exps/" + filename,
                       "native_config_sha256": digest,
                       "model_asset": "vit_base_patch16_224_in21k" if scope == "in21k" else "vit_base_patch16_224"})
    for method in METHODS:
        for setting in SETTINGS:
            for seed in range(1993, 1998):
                add(method, setting, seed)
    for method in ("ours", "sema"):
        for setting in SETTINGS:
            add(method, setting, 1993, "in21k")
        for setting in ("R50", "A50"):
            add(method, setting, 1993, "fifty_task")
    for method in METHODS:
        add(method, "C100", 1993, "smoke")
    return result


def make_config(base, spec, run_dir):
    config = dict(base)
    config.update(model_name="ours" if spec["method"] == "ours" else "sema",
                  seed=[spec["seed"]], prefix=spec["run_id"], run_dir=str(run_dir))
    if spec["method"] == "ft_adapter":
        config["ft_adapter"] = True
    if spec["scope"] == "in21k":
        config["backbone_type"] = "pretrained_vit_b16_224_in21k_adapter"
    if spec["setting"] in ("R50", "A50"):
        config.update(init_cls=4, increment=4)
    if spec["scope"] == "smoke":
        config.update(max_tasks=2, func_epoch=1, rd_epoch=1)
    return config


def ablation_specs():
    return [{"run_id": f"D-ABL-{setting}-{variant.upper()}",
             "parent_run_id": f"D-OURS-{setting}-s1993", "variant": variant,
             "setting": setting, "seed": 1993, "scope": "ablations"}
            for setting in ("A20", "V5") for variant in VARIANTS]


def load_manifest(path):
    """Reconstruct every expected config rather than trust editable metadata."""
    path = Path(path).resolve()
    manifest = load_json(path)
    if manifest.get("format_version") != 1 or manifest.get("source_revision") != REVISION:
        raise ValueError("Unsupported manifest or source revision")
    if manifest.get("ablations") != ablation_specs():
        raise ValueError("Missing or altered A20/V5 evaluation contract")
    expected = {spec["run_id"]: spec for spec in specifications()}
    actual = manifest["runs"]
    if len(actual) != len(expected) or {row["run_id"] for row in actual} != set(expected):
        raise ValueError("Manifest must contain exactly 106 full and three smoke runs")
    roots = Path(manifest["runs_root"])
    if not roots.is_absolute():
        raise ValueError("runs_root must be absolute")
    bases = {}
    for setting, (filename, _, _, _, digest) in SETTINGS.items():
        base_path = path.parent / "native" / filename
        if sha256(base_path) != digest:
            raise ValueError("Native config identity mismatch: " + setting)
        bases["exps/" + filename] = load_json(base_path)
    for row in actual:
        spec = expected[row["run_id"]]
        if set(row) != set(spec) | {"config", "config_sha256", "run_dir"}:
            raise ValueError("Unexpected run metadata fields")
        if any(row[key] != value for key, value in spec.items()):
            raise ValueError("Run specification changed: " + row["run_id"])
        run_dir = roots / row["run_id"]
        if row["run_dir"] != str(run_dir) or row["config"] != row["run_id"] + ".json":
            raise ValueError("Run path changed")
        config_path = path.parent / row["config"]
        config = load_json(config_path)
        if sha256(config_path) != row["config_sha256"] or config != make_config(bases[row["native_config"]], spec, run_dir):
            raise ValueError("Unauthorized configuration change: " + row["run_id"])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    args = parser.parse_args()
    source, output, runs_root = args.native_source.resolve(), args.output.resolve(), args.runs_root.resolve()
    bases = {}
    for filename, _, _, _, digest in SETTINGS.values():
        path = source / "exps" / filename
        if sha256(path) != digest:
            raise ValueError("Not the pinned official config: " + str(path))
        bases["exps/" + filename] = load_json(path)
    output.mkdir(parents=True, exist_ok=False)
    (output / "native").mkdir()
    for filename, _, _, _, _ in SETTINGS.values():
        (output / "native" / filename).write_bytes((source / "exps" / filename).read_bytes())
    runs = []
    for spec in specifications():
        run_dir = runs_root / spec["run_id"]
        config_path = output / (spec["run_id"] + ".json")
        save_json(config_path, make_config(bases[spec["native_config"]], spec, run_dir))
        runs.append({**spec, "config": config_path.name, "config_sha256": sha256(config_path), "run_dir": str(run_dir)})
    save_json(output / "manifest.json", {
        "format_version": 1, "source_revision": REVISION, "runs_root": str(runs_root),
        "runs": runs, "ablations": ablation_specs(),
        "scope_counts": {"main": 90, "in21k": 12, "fifty_task": 4, "smoke": 3},
        "ablation_contract": "Final full ours A20/V5 seed1993 checkpoint; native reload must pass first. Each oracle/random/uniform output is separate and cannot assert reload_exact. No training ablation or image-only duplicate.",
        "initialization_note": "timm0.9.8 IN1K alias resolves augreg2_in21k_ft_in1k; record actual pretrained_cfg, do not substitute weights.",
    })
    print(json.dumps({"manifest": str(output / "manifest.json"), "full_configs": 106, "smoke_configs": 3}))


if __name__ == "__main__":
    main()
