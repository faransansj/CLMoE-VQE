#!/usr/bin/env python3
"""Strict CPU collection of Protocol D; smoke and ablations are separate scopes.

Full scope requires all 90 main + 12 IN21K + four 50-task runs. Missing/invalid
runs produce an explicit failed report and nonzero exit, never partial tables.
Use --scope smoke for the three gating runs, or --scope ablations for the six
final-checkpoint oracle/random/uniform evaluations. No GPU is used here.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ours_core.metrics import sema_curves
from prepare_sema_configs import load_json, load_manifest, save_json, sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name, minimum=0):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= minimum, "Invalid " + name)
    return value


def timer_valid(timer):
    for key in ("warmup_batches", "observed_batches", "measured_batches", "measured_images"):
        require(type(timer[key]) is int and timer[key] >= 0, "Invalid timer count: " + key)
    require(timer["warmup_batches"] == 10, "Timing warmup must remain ten batches")
    require(timer["measured_batches"] == max(0, timer["observed_batches"] - 10), "Timer warmup accounting mismatch")
    seconds = finite(timer["seconds"], "timer seconds")
    batches, images = timer["measured_batches"], timer["measured_images"]
    require((batches == 0) == (images == 0), "Timer image count mismatch")
    require(timer["seconds_per_batch"] == (seconds / batches if batches else None), "Batch timing mismatch")
    require(timer["ms_per_image"] == (1000 * seconds / images if images else None), "Image timing mismatch")
    if not batches:
        require(seconds == 0, "Unmeasured timing must be zero seconds and null mean")


def validate_stages(run_dir, spec, config):
    rows = [json.loads(line) for line in (run_dir / "stage_metrics.jsonl").read_text().splitlines() if line.strip()]
    require(len(rows) == spec["tasks"], "Incomplete stage count")
    require([row["task"] for row in rows] == list(range(spec["tasks"])), "Unordered/duplicated stages")
    history = []
    for index, row in enumerate(rows):
        cnn = row["cnn_accy"]
        require(cnn["top1"] == cnn["grouped"]["total"], "Native top1 differs from grouped total")
        for name in ("top1", "top5"):
            require(finite(cnn[name], name) <= 100, "Accuracy outside percent range")
        history.append(cnn)
        require(row["curves"] == sema_curves(history), "Saved curve differs from native metrics")
        ranges = sorted((int(key.split("-")[0]), int(key.split("-")[1]))
                        for key in cnn["grouped"] if "-" in key)
        expected = [(0, config["init_cls"] - 1)] + [
            (config["init_cls"] + task * config["increment"],
             config["init_cls"] + (task + 1) * config["increment"] - 1) for task in range(index)]
        require(ranges == expected, "Class ranges differ from official task sizes")
        resources = row["resources"]
        for key in ("stage_wall_seconds", "total_parameters", "currently_trainable_parameters",
                    "deployed_parameters", "peak_allocated_bytes", "peak_reserved_bytes"):
            finite(resources[key], key)
        require(resources["peak_reserved_bytes"] >= resources["peak_allocated_bytes"], "Invalid allocator peaks")
        require(resources["training"] and resources["training_parameter_counts"], "Missing actual training observations")
        for phase, timer in resources["training"].items():
            timer_valid(timer)
            counts = resources["training_parameter_counts"][phase]
            require(counts and all(type(value) is int and value > 0 for value in counts), "Missing optimizer parameter counts")
        timer_valid(resources["inference"])
        require(re.fullmatch(r"[0-9a-f]{64}", row["prediction_sha256"]) is not None, "Missing ordered prediction digest")
        require(type(row["evaluation_count"]) is int and row["evaluation_count"] > 0, "Missing evaluation count")
        if spec["method"] == "ours":
            require(resources["experts"] == index + 1, "Wrong expert count")
            require(resources["stored_parameters"] == resources["deployed_parameters"], "Stored/deployed count mismatch")
            require(resources["storage_scope"] == "expert_bank_only_excludes_frozen_base", "Wrong ours storage scope")
            for key in ("router_memory_bytes", "router_coefficient_bytes"):
                finite(resources[key], key, 1)
            require(Path(row["checkpoint"]).name == f"ours_task_{index}.pth", "Wrong stage checkpoint")
        else:
            final = index == spec["tasks"] - 1
            require(resources["stored_parameters"] == (resources["total_parameters"] if final else None),
                    "Native stored count must be actual final full-network count; earlier stages are null")
            require(resources["storage_scope"] == ("full_native_network_including_frozen_base_and_rd" if final else "no_checkpoint_at_this_stage"),
                    "Native storage scope must disclose frozen backbone and RD")
            require((Path(row["checkpoint"]).name == "native_final.pth") if final else row["checkpoint"] is None,
                    "Native checkpoint is final-only")
            require(resources["router_memory_bytes"] is None and resources["router_coefficient_bytes"] is None,
                    "Native router memory is not the ours ridge-memory count")
            if spec["method"] == "ft_adapter":
                require(set(resources["training"]) == {"func"}, "FT must not train RD")
                require(resources["adapters_per_block"] and all(count == 1 for count in resources["adapters_per_block"].values()),
                        "FT unexpectedly expanded adapters")
    text = (run_dir / "train.log").read_text()
    curves = re.findall(r"CNN top1 curve:\s*(\[[^\n]*\])", text)
    require(len(curves) == len(rows), "Missing native CNN curve log lines")
    for index, curve in enumerate(curves):
        require(json.loads(curve) == rows[index]["curves"]["micro_curve"], "Log/JSON native curve mismatch")
    averages = re.findall(r"Average Accuracy \(CNN\):\s*([0-9.eE+-]+)", text)
    require(averages and float(averages[-1]) == rows[-1]["curves"]["micro_average"], "Native average log mismatch")
    return rows


def tensor_digest(tensor):
    import torch
    require(isinstance(tensor, torch.Tensor) and torch.isfinite(tensor).all().item(), "Invalid checkpoint tensor")
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(memoryview(value.numpy()).cast("B"))
    return digest.hexdigest()


def checkpoint_evidence(run_dir, spec, config, rows):
    """Read real CPU checkpoints and prove every old q/v/head tensor unchanged."""
    import torch
    paths = [run_dir / f"ours_task_{index}.pth" for index in range(spec["tasks"])]
    require(set(run_dir.glob("ours_task_*.pth")) == set(paths), "Unexpected/missing checkpoint files")
    evidence, previous, base_identity = [], {}, None
    targets = {f"blocks.{block}.attn.{proj}_proj" for block in range(12) for proj in ("q", "v")}
    for index, path in enumerate(paths):
        state = torch.load(path, map_location="cpu", weights_only=False)
        bank = state["bank"]
        require(state["task"] == index and bank["num_experts"] == index + 1, "Checkpoint stage mismatch")
        boundaries = [0, config["init_cls"]] + [config["init_cls"] + task * config["increment"] for task in range(1, index + 1)]
        require(state["boundaries"] == boundaries, "Checkpoint boundaries mismatch")
        for key, value in state["protocol"].items():
            require(value == (spec["seed"] if key == "seed" else config[key]), "Checkpoint protocol mismatch: " + key)
        saved_identity = json.loads(json.dumps(state["base_identity"], allow_nan=False))
        if base_identity is None:
            base_identity = saved_identity
        require(saved_identity == base_identity, "Base identity changed between stages")
        require(base_identity["timm_model"] == spec["model_asset"], "Wrong pretrained model alias")
        require(set(bank["projections"]) == targets, "Wrong LoRA projection set")
        tensors = {}
        for name, projection in bank["projections"].items():
            require(projection["rank"] == 8 and projection["alpha"] == 16, "LoRA settings changed")
            require(set(projection["state"]) == {f"{factor}.{expert}" for factor in ("A", "B") for expert in range(index + 1)},
                    "Wrong LoRA tensor keys")
            for key, value in projection["state"].items():
                tensors[name + "." + key] = value
        require(set(bank["modules"]) == {f"heads.{expert}.{part}" for expert in range(index + 1) for part in ("weight", "bias")},
                "Wrong local head tensor keys")
        tensors.update(bank["modules"])
        digests = {name: tensor_digest(value) for name, value in tensors.items()}
        require(all(digests.get(name) == value for name, value in previous.items()), "Previously trained expert mutated")
        parameters = sum(value.numel() for value in tensors.values())
        require(parameters == rows[index]["resources"]["stored_parameters"], "Checkpoint tensor count differs from observed resources")
        evidence.append({"task": index, "file": path.name, "sha256": sha256(path),
                         "bytes": path.stat().st_size, "stored_parameters": parameters,
                         "tensor_sha256": digests, "old_tensors_compared": len(previous), "old_experts_unchanged": True})
        previous = digests
        del state, bank, tensors
    return {"checkpoints": evidence, "base_identity": base_identity, "old_experts_unchanged": True}


def native_checkpoint_evidence(run_dir, spec, rows):
    """CPU verifies bytes; trusted fresh GPU reload verifies actual saved tensors."""
    receipt = load_json(run_dir / "native_checkpoint.json")
    path = run_dir / "native_final.pth"
    require(set(run_dir.glob("*.pth")) == {path}, "Native storage must contain exactly the final network")
    require(receipt["file"] == path.name and receipt["sha256"] == sha256(path) and receipt["bytes"] == path.stat().st_size,
            "Native final checkpoint bytes changed")
    require(receipt["task"] == spec["tasks"] - 1, "Native checkpoint is not final")
    resources = rows[-1]["resources"]
    require(receipt["stored_parameters"] == resources["stored_parameters"] == resources["total_parameters"], "Native saved parameter count mismatch")
    require(receipt["storage_scope"] == resources["storage_scope"] == "full_native_network_including_frozen_base_and_rd",
            "Native saved parameter scope mismatch")
    require(re.fullmatch(r"[0-9a-f]{64}", receipt["network_state_sha256"]) is not None, "Missing native network tensor identity")
    for key in ("prediction_sha256", "evaluation_count"):
        require(receipt[key] == rows[-1][key], "Native snapshot evaluation mismatch: " + key)
    return receipt


def prediction_evidence(path, result):
    """Verify persisted ordered arrays, not only an asserted digest string."""
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        keys = {"indices", "predictions", "targets"}
        if "network_state_sha256" not in result:
            keys.add("experts")
        require(set(archive.files) == keys, "Wrong prediction array keys")
        arrays = {key: archive[key] for key in archive.files}
    count = result["evaluation_count"]
    require(arrays["predictions"].shape == (count, 5), "Prediction shape mismatch")
    for key in keys - {"predictions"}:
        require(arrays[key].shape == (count,), "Prediction metadata shape mismatch")
    require(all(value.dtype.kind in "iu" for value in arrays.values()), "Prediction arrays must be integer-valued")
    require(np.array_equal(arrays["indices"], np.arange(count)), "Evaluation order/coverage is not complete")
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        digest.update(name.encode() + b"\0")
        digest.update(np.asarray(value, dtype="<i8").tobytes())
    require(digest.hexdigest() == result["prediction_sha256"], "Persisted ordered prediction digest mismatch")
    top1 = float(np.around((arrays["predictions"][:, 0] == arrays["targets"]).sum() * 100 / count, decimals=2))
    require(top1 == result["cnn_accy"]["top1"], "Prediction arrays disagree with native micro total")
    for label, score in result["cnn_accy"]["grouped"].items():
        if "-" in label:
            low, high = map(int, label.split("-"))
            mask = (arrays["targets"] >= low) & (arrays["targets"] <= high)
            require(mask.any(), "Missing evaluated class group")
            actual = float(np.around((arrays["predictions"][mask, 0] == arrays["targets"][mask]).sum() * 100 / mask.sum(), decimals=2))
            require(actual == score, "Prediction arrays disagree with native task group")
    return arrays


def reload_evidence(run_dir, rows, spec, evidence):
    result = load_json(run_dir / "reload.json")
    final = rows[-1]
    require(result["reload_exact"] is True and result["variant"] == "native", "Missing actual strict native reload")
    require(result["task"] == spec["tasks"] - 1, "Reload is not final stage")
    for key in ("cnn_accy", "prediction_sha256", "evaluation_count"):
        require(result[key] == final[key], "Reload mismatch: " + key)
    checkpoint = evidence["checkpoints"][-1] if spec["method"] == "ours" else evidence
    require(Path(result["checkpoint"]).name == checkpoint["file"], "Reload checkpoint mismatch")
    if spec["method"] != "ours":
        for key in ("stored_parameters", "storage_scope", "network_state_sha256"):
            require(result[key] == evidence[key], "Reloaded native state mismatch: " + key)
        require(result["checkpoint_sha256"] == evidence["sha256"], "Native reload loaded different checkpoint bytes")
    require("RELOAD_PASS exact" in (run_dir / "reload.log").read_text(), "Fresh reload did not emit exact-pass evidence")
    prediction_evidence(run_dir / "reload_predictions.npz", result)
    return result


def resource_summary(rows):
    phases = {}
    for row in rows:
        for phase, timer in row["resources"]["training"].items():
            total = phases.setdefault(phase, {"seconds": 0.0, "measured_batches": 0, "measured_images": 0})
            for key in tuple(total):
                total[key] += timer[key]
    for total in phases.values():
        total["seconds_per_batch"] = total["seconds"] / total["measured_batches"] if total["measured_batches"] else None
    inference = rows[-1]["resources"]["inference"]
    return {"stages": [row["resources"] for row in rows], "training_by_phase": phases,
            "final_inference_ms_per_image": inference["ms_per_image"],
            "final_deployed_parameters": rows[-1]["resources"]["deployed_parameters"],
            "final_stored_parameters": rows[-1]["resources"]["stored_parameters"],
            "final_storage_scope": rows[-1]["resources"]["storage_scope"],
            "final_router_memory_bytes": rows[-1]["resources"]["router_memory_bytes"],
            "final_router_coefficient_bytes": rows[-1]["resources"]["router_coefficient_bytes"],
            "peak_allocated_bytes": max(row["resources"]["peak_allocated_bytes"] for row in rows),
            "peak_reserved_bytes": max(row["resources"]["peak_reserved_bytes"] for row in rows)}


def validate_run(run_dir, spec, config, *, provenance_required=True):
    require(load_json(run_dir / "config.json") == config, "Executed config differs from manifest")
    rows = validate_stages(run_dir, spec, config)
    evidence = (checkpoint_evidence(run_dir, spec, config, rows) if spec["method"] == "ours"
                else native_checkpoint_evidence(run_dir, spec, rows))
    reload = reload_evidence(run_dir, rows, spec, evidence)
    result = {"run_id": spec["run_id"], "method": spec["method"], "scope": spec["scope"],
              "setting": spec["setting"], "seed": spec["seed"], "metrics": rows[-1]["curves"],
              "resources": resource_summary(rows), "checkpoint_evidence": evidence,
              "reload": reload, "stage_metrics_sha256": sha256(run_dir / "stage_metrics.jsonl")}
    if provenance_required:
        provenance = load_json(run_dir / "provenance.json")
        require(provenance["ok"] is True and provenance["run_id"] == spec["run_id"], "Run did not complete")
        require(provenance["scope"] == spec["scope"] and provenance["config_sha256"] == sha256(run_dir / "config.json"), "Provenance config mismatch")
        require(provenance["stage_metrics_sha256"] == result["stage_metrics_sha256"], "Stage artifact changed")
        require(provenance["checkpoint_evidence"] == evidence, "Checkpoint evidence changed")
        require(provenance["resources"] == result["resources"], "Resource evidence changed")
        expected_artifacts = {"config.json", "train.log", "stage_metrics.jsonl", "reload.json", "reload.log", "reload_predictions.npz"}
        if spec["method"] != "ours":
            expected_artifacts.add("native_checkpoint.json")
        require(set(provenance["artifacts"]) == expected_artifacts, "Incomplete artifact hash inventory")
        if spec["scope"] == "smoke":
            require(provenance["smoke_gate"] == [], "Smoke cannot claim a full-run gate")
        else:
            gates = provenance["smoke_gate"]
            expected_smokes = {f"D-SMOKE-{method}-C100-s1993" for method in ("OURS", "SEMA", "FTADAPTER")}
            require(len(gates) == 3 and {gate["run_id"] for gate in gates} == expected_smokes,
                    "Full run lacks all three completed smoke receipts")
            require(all(re.fullmatch(r"[0-9a-f]{64}", gate["provenance_sha256"]) for gate in gates), "Invalid smoke proof hash")
        for relative, digest in provenance["artifacts"].items():
            require(sha256(run_dir / relative) == digest, "Run artifact changed: " + relative)
        require(provenance["training_process"]["returncode"] == 0, "Training subprocess failed")
        identity = provenance["identity"]
        require(identity["source_revision"] == "5a4551262d659c6d93dd6c50ff814e028554fbf3", "Wrong source revision")
        require(identity["model"]["asset"] == spec["model_asset"] and identity["dataset"]["asset"] == spec["dataset_asset"], "Wrong asset identities")
        require(identity["source_files"] and identity["overlay_files"] and identity["patch_sha256"] and identity["environment_freeze"], "Missing code/environment identity")
        require(identity["model"]["files"] and identity["dataset"]["files"] and identity["gpu"], "Missing base/data/GPU evidence")
        if spec["method"] == "ours":
            require(evidence["base_identity"]["pretrained_cfg"] == identity["model"]["pretrained_cfg"], "Resolved pretrained condition mismatch")
        process = provenance["reload_process"]
        require(process["returncode"] == 0 and process["pid"] != provenance["training_process"]["pid"], "Reload must be a successful fresh process")
        require(provenance["reload_sha256"] == sha256(run_dir / "reload.json"), "Reload receipt changed")
        if spec["scope"] != "smoke":
            require(reload["evaluation_count"] == identity["dataset"]["images"]["test"], "Final evaluation does not cover the complete official test split")
        finite(provenance["training_wall_seconds"], "training wall time")
        result["training_wall_seconds"] = provenance["training_wall_seconds"]
        result["provenance_sha256"] = sha256(run_dir / "provenance.json")
        result["initialization"] = identity["model"]["pretrained_cfg"]
    return result


def validate_ablation(run_dir, contract, spec, config):
    parent = validate_run(run_dir, spec, config)
    directory = run_dir / "ablations" / contract["variant"]
    proof = load_json(directory / "provenance.json")
    result = load_json(directory / "evaluation.json")
    require(proof["ok"] is True and proof["contract"] == contract, "Incomplete ablation")
    require(proof["parent_provenance_sha256"] == parent["provenance_sha256"], "Ablation parent changed")
    require(proof["checkpoint_sha256"] == parent["checkpoint_evidence"]["checkpoints"][-1]["sha256"], "Ablation checkpoint changed")
    require(proof["evaluation_sha256"] == sha256(directory / "evaluation.json"), "Ablation output changed")
    require(proof["process"]["returncode"] == 0, "Ablation process failed")
    require(result["variant"] == contract["variant"] and result["reload_exact"] is None, "Ablation cannot claim native reload")
    require(result["task"] == spec["tasks"] - 1 and result["evaluation_count"] == parent["reload"]["evaluation_count"], "Ablation evaluation coverage mismatch")
    require(re.fullmatch(r"[0-9a-f]{64}", result["prediction_sha256"]) is not None, "Ablation prediction hash missing")
    cnn = result["cnn_accy"]
    require(cnn["top1"] == cnn["grouped"]["total"], "Ablation native total mismatch")
    groups = [finite(value, "ablation grouped score") for key, value in cnn["grouped"].items() if "-" in key]
    require(len(groups) == spec["tasks"], "Incomplete ablation task groups")
    require(set(cnn["grouped"]) == set(parent["reload"]["cnn_accy"]["grouped"]), "Ablation class range mismatch")
    for value in cnn["grouped"].values():
        require(finite(value, "ablation score") <= 100, "Ablation score outside percent range")
    require(proof["predictions_sha256"] == sha256(directory / "predictions.npz"), "Ablation prediction artifact changed")
    arrays = prediction_evidence(directory / "predictions.npz", result)
    native = prediction_evidence(run_dir / "reload_predictions.npz", parent["reload"])
    import numpy as np
    require(np.array_equal(arrays["indices"], native["indices"]) and np.array_equal(arrays["targets"], native["targets"]),
            "Ablation and native evaluation order/targets differ")
    boundaries = [config["init_cls"] + task * config["increment"] for task in range(spec["tasks"])]
    oracle = np.searchsorted(boundaries, arrays["targets"], side="right")
    if contract["variant"] == "oracle":
        require(np.array_equal(arrays["experts"], oracle), "Oracle routing is not exactly task-correct")
    elif contract["variant"] == "uniform":
        require(np.all(arrays["experts"] == -1), "Uniform evaluation unexpectedly selects one expert")
    else:
        require(np.all((arrays["experts"] >= 0) & (arrays["experts"] < spec["tasks"])), "Invalid random expert selection")
    return {**contract, "micro_final": cnn["top1"], "task_macro_final": sum(groups) / len(groups),
            "evaluation": result, "routing_counts": {str(int(expert)): int(count) for expert, count in zip(*np.unique(arrays["experts"], return_counts=True))},
            "oracle_routing_accuracy": float(np.mean(arrays["experts"] == oracle)) if contract["variant"] == "oracle" else None,
            "provenance_sha256": sha256(directory / "provenance.json")}


def aggregate_main(runs):
    tables = []
    for method in ("ours", "sema", "ft_adapter"):
        for setting in ("C100", "R5", "R10", "R20", "A20", "V5"):
            selected = sorted((row for row in runs if row["scope"] == "main" and row["method"] == method and row["setting"] == setting), key=lambda row: row["seed"])
            require([row["seed"] for row in selected] == list(range(1993, 1998)), "Incomplete five-seed group")
            item = {"method": method, "setting": setting, "seeds": [row["seed"] for row in selected], "n": 5}
            for key in ("micro_final", "micro_average", "task_macro_final", "task_macro_average"):
                values = [row["metrics"][key] for row in selected]
                item[key] = {"values": values, "mean": statistics.mean(values),
                             "std": statistics.pstdev(values), "std_ddof": 0}
            tables.append(item)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, help="Relocated artifacts root; original executed config remains unchanged")
    parser.add_argument("--scope", choices=("full", "smoke", "ablations"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    root = args.runs_root or Path(manifest["runs_root"])
    specs = {row["run_id"]: row for row in manifest["runs"]}
    selected = manifest["ablations"] if args.scope == "ablations" else [
        row for row in manifest["runs"] if (row["scope"] == "smoke") == (args.scope == "smoke")]
    report = {"protocol": "D", "scope": args.scope, "ok": False, "expected_runs": len(selected),
              "manifest_sha256": sha256(args.manifest), "runs": [], "errors": {},
              "smoke_included_in_paper_tables": False}
    for item in selected:
        try:
            spec = specs[item["parent_run_id"]] if args.scope == "ablations" else item
            config = load_json(args.manifest.parent / spec["config"])
            directory = root / spec["run_id"]
            result = validate_ablation(directory, item, spec, config) if args.scope == "ablations" else validate_run(directory, spec, config)
            report["runs"].append(result)
        except Exception as exc:
            report["errors"][item["run_id"]] = f"{type(exc).__name__}: {exc}"
    report["ok"] = not report["errors"]
    if report["ok"] and args.scope == "full":
        report["main_five_seed"] = aggregate_main(report["runs"])
        report["extensions"] = [row for row in report["runs"] if row["scope"] != "main"]
        report["resource_tables_seed1993"] = [{key: row[key] for key in ("run_id", "method", "setting", "scope", "resources", "training_wall_seconds")}
                                                    for row in report["runs"] if row["seed"] == 1993]
        reference = next(row for row in report["runs"] if row["run_id"] == "D-SEMA-C100-s1993")
        report["sema_c100_seed1993_paper_comparison"] = {"paper": {"mean": 86.98, "std": 0.57},
            "metric": "micro_final", "observed": reference["metrics"]["micro_final"],
            "difference_pp": reference["metrics"]["micro_final"] - 86.98, "pass_fail_threshold": None}
        report["ablation_scope"] = {"collected_separately": True, "expected": manifest["ablations"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    print(json.dumps({"output": str(args.output), "ok": report["ok"], "valid_runs": len(report["runs"]), "expected_runs": len(selected)}))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
