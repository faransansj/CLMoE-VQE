#!/usr/bin/env python3
"""Validate complete A stage evidence, reload equality and frozen expert tensors."""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

from ours_protocol import require, sha256
from run_ours_vlt5 import dump


def validate_run(run, reload_path):
    import torch
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    from ours_core.metrics import ap_forget_bwt_max
    provenance = json.loads((run / "provenance.json").read_text())
    reload = json.loads(reload_path.read_text())
    require(provenance.get("ok") is True and reload.get("ok") is True and reload.get("exact") is True,
            "Training/reload not successful")
    config = provenance["profile"]
    tasks = config["tasks"]
    require(reload["checkpoint_sha256"] == sha256(run / "snap/ours_final.pth"), "Reload checkpoint hash differs")
    writes = provenance["checkpoint_writes"]
    expected_paths = [*sorted((run / "snap").glob("ours_stage_*.pth")), run / "snap/ours_final.pth"]
    require(len(expected_paths) == len(tasks) + 1 and len(writes) == len(expected_paths), "Incomplete checkpoint count")
    require({row["path"]: row["sha256"] for row in writes} == {str(p): sha256(p) for p in expected_paths},
            "Checkpoint inventory/hash changed")
    previous = None
    previous_count = 0
    for index, path in enumerate(expected_paths[:-1]):
        state = torch.load(path, map_location="cpu")
        require(state["meta"]["idx"] == index and state["meta"]["task_list"] == tasks,
                "Stage metadata differs")
        bank = state["bank"]
        count = index + 1 if config["mode"] == "expand" else 1
        require(bank["num_experts"] == count, "Wrong expert count")
        if previous is not None and config["mode"] == "expand":
            for name, projection in previous["projections"].items():
                for key, value in projection["state"].items():
                    require(torch.equal(value, bank["projections"][name]["state"][key]), "Old LoRA expert changed")
            for key, value in previous["modules"].items():
                require(torch.equal(value, bank["modules"][key]), "Old registered module changed")
        previous = bank
        previous_count = count
    final = torch.load(expected_paths[-1], map_location="cpu")["bank"]
    for name, projection in previous["projections"].items():
        for key, value in projection["state"].items():
            require(torch.equal(value, final["projections"][name]["state"][key]), "Final differs from last stage")
    for key, value in previous["modules"].items():
        require(torch.equal(value, final["modules"][key]), "Final registered module differs")
    splits = ("test", "val") if config["eval_split"] == "both" else (config["eval_split"],)
    matrices = {}
    metrics = {}
    for split in splits:
        rows = [row for row in provenance["evaluation_rows"] if row["kwargs"].get("split", "test") == split]
        require(len(rows) == len(tasks), "Wrong evaluation stage count")
        matrix = {}
        for index, task in enumerate(tasks):
            matches = [row["result"] for row in rows if row["args"] == [index]]
            require(len(matches) == 1, "Missing/duplicate evaluation stage")
            result = matches[0]
            matrix[task] = result["scores"]
            require(set(matrix[task]) == set(tasks[:index + 1]), "Incomplete lower triangle")
            require(all(math.isfinite(value) for value in matrix[task].values()), "Nonfinite matrix")
        prefix = "" if split == "test" else "val_"
        saved_matrix = run / "snap" / (prefix + "results_matrix.json")
        require(json.loads(saved_matrix.read_text()) == matrix, "Saved matrix differs from observed evaluation")
        require(provenance["json_artifacts_sha256"][saved_matrix.name] == sha256(saved_matrix),
                "Saved matrix hash changed")
        matrices[split] = {"all": matrix}
        metrics[split] = {"all": ap_forget_bwt_max(matrix, tasks)}
        metrics[split]["all"]["per_task_BWT"] = {
            task: matrix[tasks[-1]][task] - matrix[task][task] for task in tasks[:-1]}
        if config["has_composition"]:
            for key, label in (("scores_comp", "novel"), ("scores_noncomp", "seen")):
                submatrix = {task: next(row["result"][key] for row in rows if row["args"] == [index])
                             for index, task in enumerate(tasks)}
                # Native composition tables exclude task0, whose training saw
                # all visual groups; retain full matrix separately as evidence.
                kept = tasks[1:]
                trimmed = {task: {name: score for name, score in submatrix[task].items() if name in kept}
                           for task in kept}
                metrics[split][label] = ap_forget_bwt_max(trimmed, kept)
                matrices[split][label] = submatrix
                suffix = "_comp" if label == "novel" else "_noncomp"
                saved_subset = run / "snap" / (prefix + "results_matrix" + suffix + ".json")
                require(json.loads(saved_subset.read_text()) == submatrix, "Saved composition matrix differs")
                metrics[split][label]["per_task_BWT"] = {
                    task: submatrix[tasks[-1]][task] - submatrix[task][task] for task in kept[:-1]}
                if config["dataset"] == "vqav2":
                    # Comp_task in pinned public Question_type.py (99ced52).
                    # Report supplementary AP alongside the native nine-type
                    # metrics; do not discard intervening learning stages.
                    six = ("q_location", "q_count", "q_action", "q_color", "q_type", "q_subcategory")
                    require(set(six).issubset(submatrix[tasks[-1]]), "Missing supplementary composition types")
                    metrics[split][label]["supplementary_6type_AP"] = sum(
                        submatrix[tasks[-1]][task] for task in six) / len(six)
    return {"ok": True, "run": str(run), "profile": config, "diagnostic_only": config["scope"] == "smoke",
            "metrics": metrics, "matrices": matrices, "reload_exact": True,
            "frozen_experts_unchanged": True, "checkpoint_hashes": writes,
            "provenance_sha256": sha256(run / "provenance.json"),
            "resources": {key: provenance.get(key) for key in
                          ("stored_parameters", "trainable_parameters", "router_memory_bytes", "wall_seconds",
                           "peak_allocated", "peak_reserved", "mean_train_step_seconds", "evaluation_ms_per_question")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--reload", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-folds", action="store_true")
    args = parser.parse_args()
    require(len(args.run) == len(args.reload), "Each run needs its own reload evidence")
    try:
        reports = [validate_run(run, reload) for run, reload in zip(args.run, args.reload)]
        if args.require_folds:
            dataset = reports[0]["profile"]["dataset"]
            expected = {"G1", "G2", "G3", "G4", "G5"} if dataset == "vqav2" else {"G0", "G1", "G2", "G3", "G4"}
            require(len(reports) == 5 and {r["profile"]["fold"] for r in reports} == expected,
                    "Five composition folds are required")
            require(all(r["profile"]["has_composition"] and r["profile"]["dataset"] == dataset
                        and not r["diagnostic_only"] for r in reports), "Incompatible fold summaries")
        report = {"ok": True, "runs": reports}
    except BaseException:
        dump(args.output, {"ok": False, "traceback": traceback.format_exc()})
        raise
    dump(args.output, report)
    print("OURS_SUMMARY_PASS", flush=True)


if __name__ == "__main__":
    main()
