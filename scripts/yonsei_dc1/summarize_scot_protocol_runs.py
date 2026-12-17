#!/usr/bin/env python3
"""Authenticate complete paired SCoT protocol runs and fresh native reloads.

--runs names training directories; each reload must be the adjacent RUN-reload
 directory produced by reload_scot_protocol.py. Full composition requires all
five readiness groups for BOTH public and paper variants; standard requires the
two variants. --smoke-gate explicitly accepts paired VQAv2 smoke folds but never
claims full-protocol completion. --output is a new JSON file. No model execution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reload_scot_protocol import (artifact_path, authenticate_run, distribution, json_value, load_json,
                                  matrix_metrics, require, selected_ids, sha256,
                                  typed_ids_equal)
from run_scot_protocol import expected_checkpoints, validate_boundaries


def amp_counts(run, provenance):
    counts = dict(attempts=0, applied=0, skipped=0)
    with (run / "amp-step-audit.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] != "amp_attempt":
                continue
            counts["attempts"] += 1
            require(isinstance(event["optimizer_called"], bool), "AMP optimizer-called evidence missing")
            if event["optimizer_called"]:
                counts["applied"] += 1
                require(event["found_inf"] == 0 and isinstance(event["clip_norm"], (int, float))
                        and math.isfinite(event["clip_norm"]), "Applied nonfinite gradient")
            else:
                counts["skipped"] += 1
    audit = provenance["amp_audit"]
    require(counts == dict(attempts=audit["amp_attempts"], applied=audit["optimizer_steps"],
                          skipped=audit["skipped_steps"]), "AMP event/provenance accounting differs")
    require(counts["applied"] > 0 and audit["scaler_instances"] == 1, "Persistent scaler/update proof missing")
    update = provenance["optimizer_update"]
    require(audit["incomplete_amp_attempt"] is None and provenance["loss_observation"]["finite"] is True
            and counts["applied"] == update["actual_optimizer_calls"] == update["finite_gradient_checked_updates"]
            and update["all_applied_gradients_finite"] is True, "Actual finite applied-update accounting differs")
    autocast = provenance["autocast_observation"]
    require(autocast["dtype"] == "torch.bfloat16" and autocast["calls"] > 0
            and autocast["calls"] == provenance["loss_observation"]["calls"] == counts["attempts"],
            "Actual BF16 forward evidence missing")
    return dict(**counts, scaler_instances=1, bf16_context_calls=autocast["calls"], all_applied_gradients_finite=True)


def native_checks(run, provenance, contract, matrices, groups):
    """Compare native printed metrics rather than replacing the native evaluator."""
    text = (run / "native.log").read_text(encoding="utf-8")
    checks = {}
    for key, label in (("AP", "accuracy"), ("Forget", "forget")):
        values = re.findall(r"\*\*\* Avg " + label + r" \*\*\*\s+([^\r\n]+)", text)
        require(len(values) == len(matrices), f"Native final {key} evidence incomplete or duplicated")
        checks[key] = {}
        for (subset, matrix), raw in zip(matrices.items(), values):
            actual = float(raw)
            expected = matrix_metrics(matrix, contract["tasks"], exclude_first=subset != "all")[key]
            require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8),
                    f"Native/recomputed {key} differs: {subset}")
            checks[key][subset] = actual
    writes = provenance["checkpoint_writes"]
    tasks = contract["tasks"]
    names = [item["name"] for item in writes]
    require(names == expected_checkpoints(tasks), "Native checkpoint inventory/order changed")
    require([item["ordinal"] for item in writes] == list(range(len(writes))), "Checkpoint write ordinals changed")
    require(len(writes) == provenance["native_checkpoint_count"] == 2 * len(tasks) + 1,
            "Native checkpoint count changed")
    require(len(names) == len(set(names)) and names.count("initial_weights.pth") == 1
            and names.count("final_model_tv.pth") == 1, "Duplicate/missing native checkpoint writes")
    for task in tasks[:-1]:
        require(names.count(task + "_ft.pth") == 1, "Task must consolidate exactly once: " + task)
    for item in writes:
        relative = "snap/" + Path(item["name"]).name
        require(provenance["artifacts_sha256"].get(relative) == item["sha256"], "Checkpoint write/hash mismatch")
    checks["checkpoint_count"] = len(writes)
    checks["one_consolidated_checkpoint_per_stage"] = True
    # Reuse the runtime's exact native boundary contract, and bind each event
    # back to the unchanged original text rather than a synthesized log.
    recorded = Counter(item["line"] for item in provenance["native_boundaries"])
    actual_lines = Counter(line.strip() for line in text.splitlines())
    require(recorded and all(actual_lines[line] == count for line, count in recorded.items()),
            "Native boundary provenance differs from original log")
    boundary_report = dict(provenance)
    validate_boundaries(boundary_report, contract, groups)
    require(boundary_report["group_segments"] == provenance["group_segments"]
            and boundary_report["group_segment_count"] == provenance["group_segment_count"],
            "Native group summary differs")
    checks["native_group_segments"] = boundary_report["group_segment_count"]
    return checks


def verify_loader(reload_root, result, expected, checkpoint_hash):
    require(typed_ids_equal(result["selected_question_ids"], expected)
            and result["selected_count"] == len(expected), "Reload native ordered coverage differs")
    indices = result["generation_dataset_indices"]
    require(sorted(indices) == list(range(len(expected))), "Reload sampler is not an exact question permutation")
    generation_order = [expected[index] for index in indices]
    require(typed_ids_equal(result["generation_question_order"], generation_order), "Reload sampler order differs")
    require(result["checkpoint_sha256"] == checkpoint_hash, "Reload subset checkpoint differs")
    prediction = result["predictions"]
    path = artifact_path(reload_root, prediction["path"])
    require(sha256(path) == prediction["sha256"], "Reload prediction artifact changed")
    rows = load_json(path)
    require(typed_ids_equal([row["question_id"] for row in rows], generation_order), "Prediction artifact coverage differs")
    require(json_value(distribution(rows)) == result["distribution"], "Prediction quality distribution changed")
    require(math.isfinite(result["native_score"]["overall"]), "Nonfinite reload native score")


def summarize_run(path):
    run, provenance, ready, contract, matrices = authenticate_run(path)
    reload_root = Path(str(run) + "-reload")
    diagnosis = load_json(reload_root / "diagnosis.json")
    require(diagnosis["kind"] == "SCoT-protocol-reload" and diagnosis["status"] == "native_reload_completed"
            and diagnosis["reload_score_agreement"] is True, "Fresh native reload did not agree")
    require(diagnosis["training_provenance_sha256"] == sha256(run / "provenance.json")
            and Path(diagnosis["training_run"]).resolve(strict=True) == run, "Reload refers to another training run")
    for key in ("dataset", "protocol", "fold", "scope", "variant", "tasks", "readiness", "readiness_sha256", "source_files_sha256"):
        require(diagnosis[key] == provenance[key], f"Reload/training identity differs: {key}")
    require(all(diagnosis["runtime"][key] == provenance["runtime"][key]
                for key in ("python", "torch", "transformers")), "Reload runtime differs from training")
    checkpoint_hash = provenance["artifacts_sha256"]["snap/final_model_tv.pth"]
    require(diagnosis["checkpoint_sha256"] == checkpoint_hash and diagnosis["training_precision"] == "bf16"
            and diagnosis["same_checkpoint_all_subsets"] is True and diagnosis["input_invariance"] is True,
            "Reload checkpoint/precision/invariance proof missing")
    loads = diagnosis["checkpoint_loads"]
    require(len(loads) == 1 and loads[0]["strict"] is True and loads[0]["finite_tensor_contract"] is True
            and not loads[0]["missing_keys"] and not loads[0]["unexpected_keys"]
            and Path(loads[0]["resolved"]).resolve(strict=True) == run / "snap/final_model_tv.pth",
            "Reload must strictly load this final checkpoint exactly once")
    policy = diagnosis["native_inference_policy"]
    require(policy == dict(added_autocast=False, forwarded_decoding_overrides=False,
                           extra_generation_calls=0, optimizer_calls=0, training_calls=0),
            "Reload native inference policy differs")
    for relative, expected in diagnosis["artifacts_sha256"].items():
        require(sha256(artifact_path(reload_root, relative)) == expected, "Reload artifact changed: " + relative)
    require(set(diagnosis["subsets"]) == set(matrices), "Reload subset set differs")
    count = 0
    group_scores = {"novel": {}, "seen": {}}
    for subset, matrix in matrices.items():
        expected_scores = matrix[contract["tasks"][-1]]
        require(set(diagnosis["subsets"][subset]) == set(expected_scores), "Reload task set differs")
        require(diagnosis["native_result_matrices"][subset][contract["tasks"][-1]] == expected_scores,
                "Reload final native matrix differs")
        for task, score in expected_scores.items():
            result = diagnosis["subsets"][subset][task]
            expected_ids = selected_ids(ready, task, subset, contract["fold"], contract["scope"])
            require(typed_ids_equal(result["selected_question_ids"], expected_ids)
                    and result["selected_count"] == len(expected_ids), "Reload selected IDs/count differ")
            require(result["score_agreement"] is True and result["native_score"]["overall"] == score
                    and result["expected_final_stage_score"] == score, "Reload native score differs")
            count += len(expected_ids)
            if subset == "seen":
                groups = result["groups"]
                require(list(groups) == [group for group in ready["groups"] if group != contract["fold"]],
                        "Reload seen group inventory/order differs")
                numerator = 0
                denominator = 0
                for group, item in groups.items():
                    ids = selected_ids(ready, task, subset, contract["fold"], contract["scope"], group=group)
                    verify_loader(reload_root, item, ids, checkpoint_hash)
                    numerator += item["native_score"]["overall"] * len(ids)
                    denominator += len(ids)
                    group_scores["seen"].setdefault(group, {})[task] = item["native_score"]["overall"]
                require(denominator == len(expected_ids) and round(numerator / denominator, 2) == score,
                        "Native seen weighted group aggregation changed")
            else:
                verify_loader(reload_root, result, expected_ids, checkpoint_hash)
                if subset == "novel":
                    group_scores["novel"].setdefault(contract["fold"], {})[task] = score
    require(count == diagnosis["selected_question_count"], "Reload total question count differs")
    require(diagnosis.get("experiment", "full") == contract.get("experiment", "full"),
            "Reload experiment differs from training")
    calls = diagnosis["generation_calls"]
    require(calls and sum(item["batch_size"] for item in calls) == count
            and all(item["autocast_enabled"] is False and item["kwargs"] == ["input_ids", "vis_inputs"]
                    for item in calls), "Native generation coverage/policy differs")
    return dict(run=str(run), reload=str(reload_root), dataset=contract["dataset"], protocol=contract["protocol"],
                variant=provenance["variant"], fold=contract["fold"], scope=contract["scope"], precision="bf16",
                experiment=contract.get("experiment", "full"),
                readiness_sha256=provenance["readiness_sha256"], groups=list(ready["groups"]),
                training_provenance_sha256=sha256(run / "provenance.json"),
                diagnosis_sha256=sha256(reload_root / "diagnosis.json"),
                metrics={subset: dict(AP=value["AP"], AF=value["Forget"], BWT=value["BWT"])
                         for subset, matrix in matrices.items()
                         for value in [matrix_metrics(matrix, contract["tasks"], exclude_first=subset != "all")]},
                final_stage_scores={subset: matrix[contract["tasks"][-1]] for subset, matrix in matrices.items()},
                group_native_scores=group_scores, amp=amp_counts(run, provenance),
                native_checks=native_checks(run, provenance, contract, matrices, ready["groups"]),
                initial_state_sha256=provenance["initialization"]["model_state_sha256_before_training"],
                checkpoint_sha256=checkpoint_hash, reload_score_agreement=True, selected_question_count=count,
                prediction_usefulness=diagnosis["prediction_usefulness"], runtime=provenance["runtime"])


def aggregate(results, smoke_gate):
    require(results and len({item["run"] for item in results}) == len(results), "Duplicate or missing runs")
    require(len({item["protocol"] for item in results}) == 1, "Do not mix protocols in one summary")
    require(len({item["experiment"] for item in results}) == 1, "Do not mix ablation conditions")
    scope = "smoke" if smoke_gate else "full"
    require(all(item["scope"] == scope for item in results), "Smoke needs --smoke-gate; full summary needs full runs")
    require(len({item["readiness_sha256"] for item in results}) == 1, "Runs use different authenticated readiness")
    require(all(item["groups"] == results[0]["groups"] for item in results), "Readiness fold order differs")
    composition = results[0]["protocol"].endswith("-composition")
    variants = {}
    folds_by_variant = {}
    for variant in ("public", "paper"):
        runs = [item for item in results if item["variant"] == variant]
        require(runs and len({item["fold"] for item in runs}) == len(runs), "Missing variant or duplicated variant/fold")
        folds = {item["fold"] for item in runs}
        expected = set(results[0]["groups"]) if composition else {None}
        require(folds <= expected, "Unknown composition fold")
        if not smoke_gate:
            require(folds == expected and (not composition or len(expected) == 5), "Full composition requires all five folds per variant")
        elif not composition:
            require(folds == {None}, "Standard smoke gate requires both standard variants")
        folds_by_variant[variant] = folds
        metrics = {subset: {metric: sum(item["metrics"][subset][metric] for item in runs) / len(runs)
                            for metric in ("AP", "AF", "BWT")} for subset in runs[0]["metrics"]}
        per_group = {}
        if composition:
            for group in results[0]["groups"]:
                entry = {}
                for subset in ("novel", "seen"):
                    values = []
                    for item in runs:
                        scores = item["group_native_scores"][subset].get(group)
                        if scores:
                            values.append(dict(fold=item["fold"], AP=sum(scores.values()) / len(scores),
                                               per_task_scores=scores))
                    entry[subset] = dict(observed_folds=len(values), per_fold=values,
                                         mean_AP=sum(item["AP"] for item in values) / len(values) if values else None)
                per_group[group] = entry
        variants[variant] = dict(folds=[item["fold"] for item in runs], fold_mean_metrics=metrics,
            per_group_novel_seen=per_group, runs=runs,
            amp_totals={key: sum(item["amp"][key] for item in runs)
                        for key in ("attempts", "applied", "skipped", "bf16_context_calls")})
    require(set(item["variant"] for item in results) == {"public", "paper"}, "Unexpected helper variant")
    require(folds_by_variant["public"] == folds_by_variant["paper"], "Variants cover different folds")
    for fold in folds_by_variant["public"]:
        pair = [item for item in results if item["fold"] == fold]
        require(len({item["initial_state_sha256"] for item in pair}) == 1, "Paired variants have different initial states")
    return dict(protocol=results[0]["protocol"], scope=scope, smoke_gate=smoke_gate,
                experiment=results[0]["experiment"],
                full_protocol_claim=not smoke_gate, original_paper_reproduction=False,
                condition="approved pretrained-preserving BF16; public/paper task-vector helper variants",
                fold_aggregation="Unweighted arithmetic mean over folds; native seen scores retain dataset-count weighting within each task.",
                complete_five_folds_per_variant=composition and all(len(folds) == 5 for folds in folds_by_variant.values()),
                variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-gate", action="store_true", help="Explicit diagnostic gate; never a full-protocol claim")
    args = parser.parse_args()
    report = dict(kind="SCoT-protocol-summary", schema_version=1, ok=False, errors=[], runs=[])
    # Reserve the new output before reading large evidence so existing summaries
    # can never be silently replaced, including on failure.
    with args.output.open("x", encoding="utf-8") as stream:
        for path in args.runs:
            try:
                report["runs"].append(summarize_run(path))
            except Exception as error:
                report["errors"].append(dict(run=str(path), type=type(error).__name__, message=str(error)))
        if not report["errors"]:
            try:
                report.update(aggregate(report["runs"], args.smoke_gate))
            except Exception as error:
                report["errors"].append(dict(type=type(error).__name__, message=str(error)))
        report["ok"] = not report["errors"]
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(ok=report["ok"], output=str(args.output), errors=report["errors"])))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
