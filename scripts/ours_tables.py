#!/usr/bin/env python3
"""Render paper-protocol tables from complete recovered collector JSON evidence.

Usage: python scripts/ours_tables.py --input DIR --output docs/ours-results.md
Use --protocol A|B|C|D for an explicitly intermediate, protocol-specific report.
Only collector documents are consumed; recorded remote paths are never opened.
All selected protocols must validate before the output is atomically replaced.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from ours_paper_rows import render as render_paper
from ours_table_comparisons import a_comparison


# Load the existing, stdlib-only metrics module without importing the package's
# torch-dependent expert/router exports on the local aggregation machine.
_METRIC_SPEC = importlib.util.spec_from_file_location(
    "_ours_table_metrics", Path(__file__).resolve().parents[1] / "ours_core" / "metrics.py")
_METRICS = importlib.util.module_from_spec(_METRIC_SPEC)
_METRIC_SPEC.loader.exec_module(_METRICS)
ap_forget_bwt_max = _METRICS.ap_forget_bwt_max

SIX_TYPES = ("q_location", "q_count", "q_action", "q_color", "q_type", "q_subcategory")
VARIANTS = ("native", "oracle", "image", "question", "random", "uniform")
RESOURCE_KEYS = ("stored_parameters", "trainable_parameters", "router_memory_bytes",
                 "wall_seconds", "peak_allocated", "peak_reserved",
                 "mean_train_step_seconds", "evaluation_ms_per_question")
TASKS = {
    "vqav2": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count",
              "q_action", "q_color", "q_type", "q_subcategory", "q_causal"],
    "nextqa": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"],
}


def training_contracts():
    contracts = {}
    for short, dataset, folds in (("VQA", "vqav2", range(1, 6)),
                                  ("NQA", "nextqa", range(5))):
        for fold in (None, *(f"G{i}" for i in folds)):
            name = f"A-{short}-" + ("STD" if fold is None else f"COMP-{fold}")
            contracts[name] = dict(dataset=dataset, fold=fold, mode="expand", lr=1e-4,
                                   eval_split="both" if name == "A-VQA-STD" else "test")
    for name in ("A-VQA-STD", "A-VQA-COMP-G1", "A-NQA-STD", "A-NQA-COMP-G0"):
        contracts[name + "-NOEXP"] = {**contracts[name], "mode": "no_expansion", "eval_split": "test"}
    for suffix, lr in (("LR3E4", 3e-4), ("LR1E3", 1e-3)):
        contracts["A-VQA-STD-" + suffix] = {**contracts["A-VQA-STD"], "lr": lr, "eval_split": "val"}
    return contracts


TRAINING = training_contracts()
EVALUATIONS = {"A-XFER-VQA": ("A-VQA-STD", "transfer"),
               "A-XFER-NQA": ("A-NQA-STD", "transfer")}
for _prefix, _mode in (("ABL", "routing"), ("MEM", "memory")):
    for _suffix, _train in (("VQA-STD", "A-VQA-STD"), ("VQA-G1", "A-VQA-COMP-G1"),
                             ("NQA-STD", "A-NQA-STD"), ("NQA-G0", "A-NQA-COMP-G0")):
        EVALUATIONS[f"A-{_prefix}-{_suffix}"] = (_train, _mode)


class EvidenceError(ValueError):
    """Evidence cannot support a complete Protocol A report."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def number(value, context):
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{context}: expected a finite number")
    require(math.isfinite(value), f"{context}: nonfinite number")
    return value


def digest(value, context):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"{context}: missing/invalid SHA-256")


def same_number(value, expected, context):
    require(math.isclose(number(value, context), expected, rel_tol=1e-10, abs_tol=1e-10),
            f"{context}: reported {value!r} != recomputed {expected!r}")


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def run_id(report):
    value = report.get("run")
    require(isinstance(value, str) and value, "summary run identifier is missing")
    return Path(value).name


def load_summaries(directory):
    """Discover summary-shaped JSON, excluding unrelated recovered artifacts."""
    require(directory.is_dir(), f"Input directory does not exist: {directory}")
    training, evaluations, sources, errors = {}, {}, {}, []
    ignored_smoke = 0
    for path in sorted(directory.rglob("*.json")):
        # Recovered raw predictions/provenance are not aggregation inputs. The
        # summary filename convention also makes failed summaries identifiable
        # when the producer could not include a runs/profile field.
        if "summary" not in path.name.lower():
            continue
        try:
            raw = path.read_bytes()
            root = json.loads(raw, object_pairs_hook=object_pairs)
            require(isinstance(root, dict), "summary root must be an object")
            if root.get("protocol") in ("B", "C", "D"):
                continue
            if root.get("kind") == "a_evaluation":
                reports, target, expected = [root], evaluations, EVALUATIONS
            elif "runs" in root:
                require(isinstance(root["runs"], list), "runs must be a list")
                reports, target, expected = root["runs"], training, TRAINING
            elif root.get("ok") is False:
                raise EvidenceError("failed summary without run identity; recover successful full summary evidence")
            else:
                raise EvidenceError("unrecognized summary schema (expected runs or kind=a_evaluation)")
            for report in reports:
                require(isinstance(report, dict), "run summary must be an object")
                profile = report.get("profile", {})
                if isinstance(profile, dict) and profile.get("scope") == "smoke" and report.get("diagnostic_only") is True:
                    ignored_smoke += 1
                    continue
                name = run_id(report)
                require(name in expected, f"unexpected/noncanonical full run ID {name}")
                require(root.get("ok") is True and report.get("ok") is True,
                        f"{name}: selected full summary failed")
                require(name not in target, f"{name}: duplicate full run evidence")
                require(isinstance(profile, dict) and profile.get("scope") == "full"
                        and report.get("diagnostic_only") is False,
                        f"{name}: full scope and diagnostic_only=false are required")
                target[name] = report
                sources[name] = {"path": str(path.relative_to(directory)),
                                 "sha256": hashlib.sha256(raw).hexdigest()}
        except (EvidenceError, OSError, ValueError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    missing = sorted((set(TRAINING) - set(training)) | (set(EVALUATIONS) - set(evaluations)))
    if missing:
        errors.append("Missing full run IDs: " + ", ".join(missing))
    require(not errors, "\n".join(errors))
    return training, evaluations, sources, ignored_smoke


def validate_profile(profile, contract, context):
    for key, expected in contract.items():
        require(profile.get(key) == expected and type(profile.get(key)) is type(expected),
                f"{context}: profile {key} must be {expected!r}")
    composition = contract["fold"] is not None
    dataset = contract["dataset"]
    expected = dict(protocol=f"{dataset}-{'composition' if composition else 'standard'}",
                    scope="full", has_composition=composition, memory=False,
                    seed=66666 if dataset == "vqav2" else (6666 if composition else 10),
                    epochs=3, train_topk=-1, valid_topk=-1,
                    router_memory=500 if dataset == "vqav2" else 62)
    for key, value in expected.items():
        require(profile.get(key) == value and type(profile.get(key)) is type(value),
                f"{context}: profile {key} must be {value!r}")
    for key, value in (("rank", 8), ("alpha", 16), ("ours_rank", 8), ("ours_alpha", 16)):
        if key in profile:
            require(profile[key] == value and not isinstance(profile[key], bool),
                    f"{context}: unapproved {key}")
    require(profile.get("tasks") == TASKS[dataset],
            f"{context}: task sequence differs from the approved native protocol")


def validate_resources(resources, context):
    require(isinstance(resources, dict), f"{context}: resources object missing")
    for key, value in resources.items():
        if value is not None:
            require(number(value, f"{context}/{key}") >= 0, f"{context}/{key}: negative resource")


def validate_metrics(metrics, matrices, profile, context, full_transfer=False):
    tasks = profile["tasks"]
    subsets = {"all", "novel", "seen"} if profile["has_composition"] else {"all"}
    require(isinstance(metrics, dict) and set(metrics) == subsets, f"{context}: metric subsets differ")
    require(isinstance(matrices, dict) and set(matrices) == subsets, f"{context}: matrix subsets differ")
    for subset in ("all", "novel", "seen"):
        if subset not in subsets:
            continue
        matrix = matrices[subset]
        kept = tasks if subset == "all" else tasks[1:]
        require(isinstance(matrix, dict) and set(matrix) == set(tasks),
                f"{context}/{subset}: incomplete stage keys")
        for index, stage in enumerate(tasks):
            evaluated = tasks if full_transfer else tasks[:index + 1]
            if subset != "all":
                evaluated = [task for task in evaluated if task != tasks[0]]
            row = matrix[stage]
            require(isinstance(row, dict) and set(row) == set(evaluated),
                    f"{context}/{subset}/{stage}: incomplete or unexpected cells")
            for task, value in row.items():
                number(value, f"{context}/{subset}/{stage}/{task}")
        lower = {stage: {task: matrix[stage][task] for task in kept[:index + 1]}
                 for index, stage in enumerate(kept)}
        calculated = ap_forget_bwt_max(lower, kept)
        reported = metrics[subset]
        require(isinstance(reported, dict), f"{context}/{subset}: invalid metrics")
        for key, value in calculated.items():
            same_number(reported.get(key), value, f"{context}/{subset}/{key}")
        bwt = reported.get("per_task_BWT")
        require(isinstance(bwt, dict) and set(bwt) == set(kept[:-1]),
                f"{context}/{subset}: incomplete per-task BWT")
        for task in kept[:-1]:
            same_number(bwt[task], matrix[tasks[-1]][task] - matrix[task][task],
                        f"{context}/{subset}/per_task_BWT/{task}")
        if subset != "all" and profile["dataset"] == "vqav2":
            same_number(reported.get("supplementary_6type_AP"),
                        sum(matrix[tasks[-1]][task] for task in SIX_TYPES) / len(SIX_TYPES),
                        f"{context}/{subset}/supplementary_6type_AP")


def validate_training(name, report):
    profile = report["profile"]
    validate_profile(profile, TRAINING[name], name)
    for key in ("ok", "reload_exact", "frozen_experts_unchanged"):
        require(report.get(key) is True, f"{name}: {key}=true is required")
    digest(report.get("provenance_sha256"), f"{name}/provenance_sha256")
    checkpoints = report.get("checkpoint_hashes")
    tasks = profile["tasks"]
    expected = {f"ours_stage_{index:02d}_{task}.pth" for index, task in enumerate(tasks)} | {"ours_final.pth"}
    require(isinstance(checkpoints, list) and len(checkpoints) == len(expected),
            f"{name}: incomplete checkpoint inventory")
    names = set()
    for checkpoint in checkpoints:
        require(isinstance(checkpoint, dict) and isinstance(checkpoint.get("path"), str),
                f"{name}: invalid checkpoint entry")
        checkpoint_path = Path(checkpoint["path"])
        require(checkpoint_path.parent == Path(report["run"]) / "snap",
                f"{name}: checkpoint path does not identify this run")
        names.add(checkpoint_path.name)
        digest(checkpoint.get("sha256"), f"{name}/{checkpoint_path.name}")
    require(names == expected, f"{name}: checkpoint stage/task inventory differs")
    splits = {"test", "val"} if profile["eval_split"] == "both" else {profile["eval_split"]}
    require(isinstance(report.get("metrics"), dict) and set(report["metrics"]) == splits,
            f"{name}: metric splits differ (LR sensitivity is validation-only)")
    require(isinstance(report.get("matrices"), dict) and set(report["matrices"]) == splits,
            f"{name}: matrix splits differ")
    for split in sorted(splits):
        validate_metrics(report["metrics"][split], report["matrices"][split], profile, f"{name}/{split}")
    validate_resources(report.get("resources"), name)


def validate_routing(series, profile, transfer, context):
    tasks = profile["tasks"]
    accuracy = series.get("routing_accuracy_by_stage")
    counts = series.get("routing_counts_by_stage")
    require(isinstance(accuracy, list) and isinstance(counts, list)
            and len(accuracy) == len(counts) == len(tasks), f"{context}: incomplete routing stages")
    for index, stage_counts in enumerate(counts):
        evaluated = tasks if transfer else tasks[:index + 1]
        require(isinstance(stage_counts, dict) and set(stage_counts) == set(evaluated),
                f"{context}: incomplete routing tasks at stage {index}")
        correct = total = 0
        for task, experts in stage_counts.items():
            require(isinstance(experts, dict) and experts, f"{context}: empty routing histogram")
            for expert, count in experts.items():
                require(isinstance(expert, str) and re.fullmatch(r"-?\d+", expert) is not None,
                        f"{context}: invalid expert identifier")
                allowed = expert == "-1" if series["variant"] == "uniform" else expert in {str(i) for i in range(index + 1)}
                require(allowed, f"{context}: expert outside available bank")
                require(type(count) is int and count >= 0, f"{context}: invalid routing count")
                total += count
                if expert == str(tasks.index(task)):
                    correct += count
            require(sum(experts.values()) > 0, f"{context}: empty task routing coverage")
        require(total > 0, f"{context}: no routing coverage")
        same_number(accuracy[index], correct / total, f"{context}/routing_accuracy/{index}")
        if series["variant"] == "oracle":
            require(accuracy[index] == 1.0, f"{context}: oracle routing is not exact")


def validate_evaluation(name, report, training):
    parent, mode = EVALUATIONS[name]
    train = training[parent]
    require(report.get("mode") == mode, f"{name}: evaluation mode must be {mode}")
    require(report["profile"] == train["profile"], f"{name}: evaluation/training profile mismatch")
    require(report.get("training_provenance_sha256") == train["provenance_sha256"],
            f"{name}: training provenance link differs from {parent}")
    digest(report.get("evaluation_sha256"), f"{name}/evaluation_sha256")
    profile = report["profile"]
    limits = (100, 200, 300, 400, 500) if profile["dataset"] == "vqav2" else (12, 25, 37, 50, 62)
    expected = ({(variant, None) for variant in VARIANTS} if mode == "routing" else
                {("native", limit) for limit in limits} if mode == "memory" else {("native", None)})
    series = report.get("series")
    require(isinstance(series, list) and len(series) == len(expected), f"{name}: incomplete series")
    found = set()
    for item in series:
        require(isinstance(item, dict), f"{name}: invalid series")
        variant, limit = item.get("variant"), item.get("limit")
        require(isinstance(variant, str) and (limit is None or type(limit) is int),
                f"{name}: invalid variant/limit")
        pair = (variant, limit)
        require(pair in expected and pair not in found, f"{name}: unexpected or duplicate series {pair}")
        found.add(pair)
        context = f"{name}/{variant}/{limit}"
        validate_metrics(item.get("metrics"), item.get("matrices"), profile, context, mode == "transfer")
        validate_routing(item, profile, mode == "transfer", context)
        if variant == "native" and limit in (None, profile["router_memory"]):
            for subset, matrix in train["matrices"]["test"].items():
                for stage, scores in matrix.items():
                    for task, value in scores.items():
                        require(item["matrices"][subset][stage][task] == value,
                                f"{context}: native/full-memory score differs from training: {subset}/{stage}/{task}")
    validate_resources(report.get("resources"), name)


def validate_all(training, evaluations):
    errors = []
    for name in TRAINING:
        try:
            validate_training(name, training[name])
        except (EvidenceError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    require(not errors, "\n".join(errors))
    for dataset in ("vqav2", "nextqa"):
        profiles = [report["profile"] for report in training.values() if report["profile"]["dataset"] == dataset]
        require(all(profile["tasks"] == profiles[0]["tasks"] for profile in profiles),
                f"{dataset}: task order differs between approved runs/folds")
    for name in EVALUATIONS:
        try:
            validate_evaluation(name, evaluations[name], training)
        except (EvidenceError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    require(not errors, "\n".join(errors))


def cell(value):
    if value is None:
        return "not recorded"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(cell, row)) + " |" for row in rows)]) + "\n"


def metric_rows(name, metrics):
    return [[name, subset, values["AP"], values["Forget"], values["BWT"]]
            for subset, values in metrics.items()]


def render_matrix(matrix, tasks):
    return table(["Stage / evaluated task", *tasks],
                 [[stage, *(matrix[stage].get(task, "—") for task in tasks)] for stage in tasks])


def render_report(training, evaluations, sources, ignored_smoke):
    parts = ["# Ours — Protocol A (Phase 2.5)\n",
             "This report covers only the approved 18 full training runs and 10 evaluation runs "
             "for VL-T5 / VQACL–QUAD Protocol A; it makes no B/C/D completion claim. "
             "Primary-paper rows and measured campaign rows are labeled separately. "
             "Measured SCoT results are not relabeled as paper values or inferred from ours summaries. "
             "No smoke measurements are included.\n",
             "## Definitions and evidence policy\n",
             "AP is the final-stage task mean. Forget is max-based: for each old task, take its best "
             "score from its own stage through the penultimate stage, subtract its final score, "
             "then average; negative values are retained. BWT is final minus diagonal, averaged "
             "over old tasks, not the negative of max-based Forget. Per-task BWT omits only the "
             "last task (which has no later stage). Scores retain the native scorer's scale.\n",
             "Composition novel/seen metrics exclude task0, whose training included all visual groups: "
             "native VQAv2 uses nine tasks and NExT-QA seven. Original stage/task matrices remain "
             "intact below; — denotes a structurally unevaluated cell, never zero. The supplementary "
             "VQAv2 six-type AP uses exactly " + ", ".join(SIX_TYPES) + ". It is not native nine-task AP.\n",
             "Five-fold means are unweighted means of all five composition folds, not seed means "
             "or mean±std. Each setting uses one approved seed (VQAv2 66666, NExT-QA standard 10, "
             "NExT-QA composition 6666); no significance or multi-seed claim is made. All main runs "
             "retain LR 1e-4. LR sensitivity is validation-only and never selects or changes main LR.\n",
             "Training/reload/frozen-expert/checkpoint attestations are CPU-summary evidence; this "
             "local tool recomputes metrics and cross-checks evaluation provenance and native cells, "
             "but does not reopen remote checkpoints or reauthenticate their contents. Resource nulls "
             "are displayed as ‘not recorded’, not filled. "
             f"Ignored diagnostic summary entries: {ignored_smoke}.\n",
             render_paper("A", table, lambda paper, reference, headers:
                          a_comparison(paper, reference, headers, training, evaluations, sys.modules[__name__])),
             "Campaign A preserves pretrained T5 with BF16 and frozen backbone, unlike a claim "
             "of reproducing the original paper initialization. Native VQAv2 scoring, NExT-QA WUPS, "
             "and six-type versus native composition denominators remain distinct. Paper table "
             "inconsistencies are preserved, not silently reconciled.\n",
             "## Standard results — VQACL Table 1 / QUAD Tables 1–2\n"]
    headers = ["Run", "Subset", "AP", "Forget (max)", "BWT (diagonal)"]
    parts.append(table(headers, [row for name in ("A-VQA-STD", "A-NQA-STD")
                                 for row in metric_rows(name, training[name]["metrics"]["test"])]))
    parts.append("## Composition — all five folds (VQACL Tables 1–2 / QUAD Tables 1–2)\n")
    for short, folds in (("VQA", range(1, 6)), ("NQA", range(5))):
        names = [f"A-{short}-COMP-G{fold}" for fold in folds]
        rows = [row for name in names for row in metric_rows(name, training[name]["metrics"]["test"])]
        for subset in ("all", "novel", "seen"):
            rows.append([f"{short} five-fold mean", subset,
                         *(sum(training[name]["metrics"]["test"][subset][key] for name in names) / 5
                           for key in ("AP", "Forget", "BWT"))])
        parts.extend([f"### {short}: native {'9' if short == 'VQA' else '7'}-task novel/seen\n",
                      table(headers, rows)])
    six_names = [f"A-VQA-COMP-G{fold}" for fold in range(1, 6)]
    six_rows = [[name, *(training[name]["metrics"]["test"][subset]["supplementary_6type_AP"]
                        for subset in ("novel", "seen"))] for name in six_names]
    six_rows.append(["VQA five-fold mean", *(sum(training[name]["metrics"]["test"][subset]["supplementary_6type_AP"]
                                                  for name in six_names) / 5 for subset in ("novel", "seen"))])
    parts.extend(["### Supplementary VQAv2 six-type AP (separate denominator)\n",
                  table(["Run", "Novel six-type AP", "Seen six-type AP"], six_rows),
                  "## No-expansion training ablation\n",
                  "These are ours-specific conditions, not renamed VQACL/QUAD components. "
                  "No-expansion continues training one expert; its frozen-expert attestation has "
                  "no prior expert to protect.\n"])
    noexp = []
    for name in TRAINING:
        if name.endswith("-NOEXP"):
            for run in (name.removesuffix("-NOEXP"), name):
                noexp.extend(metric_rows(run, training[run]["metrics"]["test"]))
    parts.append(table(headers, noexp))
    parts.extend(["## Routing ablations — six variants at every stage\n",
                  "Native, oracle, image-only, question-only, random and uniform are evaluated "
                  "without retraining. Routing accuracy is question-weighted, not task-macro; "
                  "uniform uses expert sentinel -1 and its recorded routing accuracy is not "
                  "a hard-router selection accuracy.\n"])
    for name, (_, mode) in EVALUATIONS.items():
        if mode != "routing":
            continue
        report = evaluations[name]
        parts.append(f"### {name}\n")
        parts.append(table(headers, [row for item in report["series"]
                                     for row in metric_rows(item["variant"], item["metrics"])]))
        if report["profile"]["dataset"] == "vqav2" and report["profile"]["has_composition"]:
            parts.append(table(["Variant", "Novel six-type AP", "Seen six-type AP"],
                               [[item["variant"], *(item["metrics"][subset]["supplementary_6type_AP"]
                                                    for subset in ("novel", "seen"))] for item in report["series"]]))
    parts.extend(["## Router-memory sensitivity — five prefixes\n",
                  "Limits are exemplars per learned task, not replay memory. Total exemplars "
                  "below are the final-stage prefix capacity (task count × limit), not measured "
                  "bytes or a promise that all tasks supply that many exemplars. VQAv2 limits "
                  "100/200/300/400/500 give capacities 1000–5000; NExT-QA limits 12/25/37/50/62 "
                  "give 96/200/296/400/496 (integer per-task approximation to nominal 100–500). "
                  "Full-memory scores are required to equal main training scores exactly.\n"])
    for name, (_, mode) in EVALUATIONS.items():
        if mode != "memory":
            continue
        report = evaluations[name]
        parts.append(f"### {name}\n")
        rows = []
        for item in report["series"]:
            for subset, values in item["metrics"].items():
                rows.append([item["limit"], len(report["profile"]["tasks"]) * item["limit"], subset,
                             values["AP"], values["Forget"], values["BWT"]])
        parts.append(table(["Prefix/task", "Final prefix capacity", "Subset", "AP", "Forget (max)", "BWT (diagonal)"], rows))
        if report["profile"]["dataset"] == "vqav2" and report["profile"]["has_composition"]:
            parts.append(table(["Prefix/task", "Novel six-type AP", "Seen six-type AP"],
                               [[item["limit"], *(item["metrics"][subset]["supplementary_6type_AP"]
                                                 for subset in ("novel", "seen"))] for item in report["series"]]))
    parts.append("## LR sensitivity — validation AP only\n")
    lr_names = ("A-VQA-STD", "A-VQA-STD-LR3E4", "A-VQA-STD-LR1E3")
    parts.append(table(["Run", "LR", "Split", "AP", "Role"],
                       [[name, training[name]["profile"]["lr"], "val", training[name]["metrics"]["val"]["all"]["AP"],
                         "fixed main" if name == "A-VQA-STD" else "sensitivity only"] for name in lr_names]))
    baseline = training["A-VQA-STD"]["metrics"]["val"]["all"]["AP"]
    alerts = [name for name in lr_names[1:] if training[name]["metrics"]["val"]["all"]["AP"] - baseline >= 2]
    if alerts:
        parts.append("Validation AP exceeds fixed main by at least 2 points for " + ", ".join(alerts)
                     + "; a main-LR change would require separate approval. No change or selection is made here.\n")
    parts.append("## All training stage matrices and per-task BWT\n")
    for name in TRAINING:
        report = training[name]
        tasks = report["profile"]["tasks"]
        parts.append(f"### {name}\n")
        for split, matrices in report["matrices"].items():
            for subset, matrix in matrices.items():
                parts.extend([f"#### {split} / {subset}\n", render_matrix(matrix, tasks),
                              table(["Old task", "BWT (final − diagonal)"],
                                    report["metrics"][split][subset]["per_task_BWT"].items())])
                supplementary = report["metrics"][split][subset].get("supplementary_6type_AP")
                if supplementary is not None:
                    parts.append(table(["Supplementary six-type AP"], [[supplementary]]))
    parts.append("## Evaluation learning curves, matrices and routing histograms\n")
    parts.append("Transfer retains the entire T×T matrix including future tasks; reported AP/Forget/BWT "
                 "are computed only from its lower triangle. No unmeasured pre-training baseline or "
                 "forward-transfer metric is inferred. Routing and memory matrices retain seen-task cells.\n")
    for name, (_, mode) in EVALUATIONS.items():
        report = evaluations[name]
        tasks = report["profile"]["tasks"]
        parts.append(f"### {name} ({mode})\n")
        for item in report["series"]:
            label = item["variant"] + (f" / prefix {item['limit']}" if item["limit"] is not None else "")
            parts.append(f"#### {label}\n")
            parts.append(table(headers, metric_rows(label, item["metrics"])))
            for subset, matrix in item["matrices"].items():
                parts.extend([f"##### {subset}\n", render_matrix(matrix, tasks),
                              table(["Old task", "BWT (final − diagonal)"], item["metrics"][subset]["per_task_BWT"].items())])
            parts.append(table(["Stage", "Question-weighted routing accuracy"],
                               zip(tasks, item["routing_accuracy_by_stage"])))
            parts.append(table(["Stage", "Evaluated task", "Expert", "Question count"],
                               [[tasks[index], task, expert, count]
                                for index, counts in enumerate(item["routing_counts_by_stage"])
                                for task, experts in counts.items() for expert, count in experts.items()]))
    parts.extend(["## Resources\n",
                  "Parameter counts are model parameters; router memory is bytes; wall/step times "
                  "are seconds; inference is milliseconds/question; allocator peaks are bytes. "
                  "Evaluation resources describe the whole evaluation job, not individual variants.\n"])
    reports = {**training, **evaluations}
    parts.append(table(["Run", *RESOURCE_KEYS], [[name, *(report["resources"].get(key) for key in RESOURCE_KEYS)]
                                               for name, report in reports.items()]))
    parts.append("## Training evidence inventory\n")
    for name in TRAINING:
        report = training[name]
        parts.extend([f"### {name}\n",
                      table(["Evidence", "Value"], [
                          ["Recorded run", report["run"]], ["Summary file", sources[name]["path"]],
                          ["Summary SHA-256", sources[name]["sha256"]],
                          ["Training provenance SHA-256", report["provenance_sha256"]],
                          ["Separate-process reload exact", "true"], ["Frozen experts unchanged", "true"],
                          ["Profile", json.dumps(report["profile"], sort_keys=True)]]),
                      table(["Checkpoint path", "SHA-256"],
                            [[row["path"], row["sha256"]] for row in report["checkpoint_hashes"]])])
    parts.append("## Evaluation provenance links\n")
    parts.append(table(["Run", "Training run", "Training provenance SHA-256", "Evaluation SHA-256", "Summary file", "Summary SHA-256"],
                       [[name, EVALUATIONS[name][0], report["training_provenance_sha256"], report["evaluation_sha256"],
                         sources[name]["path"], sources[name]["sha256"]] for name, report in evaluations.items()]))
    return "\n".join(parts)


def _render_a_qualitative(directory, training, sources, required):
    paths = sorted(directory.rglob("report-A.json"))
    if not paths and not required:
        return "\n## Qualitative examples\n\nREPORT-QUAL-A has not been recovered; this is an intermediate quantitative A report.\n"
    require(len(paths) == 1, "REPORT-QUAL-A requires one recovered report-A.json")
    raw = paths[0].read_bytes()
    report = json.loads(raw, object_pairs_hook=object_pairs)
    require(report.get("ok") is True and report.get("protocol") == "A"
            and report.get("role") == "qualitative" and report.get("diagnostic_only") is False,
            "REPORT-QUAL-A is not certified retained full-test evidence")
    manifest = directory / Path(report["manifest"]["path"]).name
    require(manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest() == report["manifest"]["sha256"],
            "REPORT-QUAL-A submission manifest changed")
    expected = (("standard", "q_recognition", None, "A-VQA-STD"),
                ("novel G1", "q_location", "G1", "A-VQA-COMP-G1"))
    require(len(report["panels"]) == len(expected), "REPORT-QUAL-A requires both standard and novel panels")
    parts = ["\n## Retained qualitative examples — VQACL supplement Fig.2\n",
             report["selection_rule"] + "\n", report["condition"] + "\n",
             f'Primary source: [{report["paper"]}]({report["paper_url"]}). No new inference or answer-based selection.\n']
    for panel, (name, task, fold, parent) in zip(report["panels"], expected):
        require((panel["name"], panel["task"], panel["fold"]) == (name, task, fold),
                "REPORT-QUAL-A selection protocol differs")
        digest(panel["selection_ids_sha256"], name + " selection")
        digest(panel["partition"]["sha256"], name + " native partition")
        require(isinstance(panel["selection_count"], int) and panel["selection_count"] >= 5,
                "REPORT-QUAL-A native selection is incomplete")
        require(set(panel["sources"]) == {"ours", "no_expansion"}, "REPORT-QUAL-A method pair differs")
        for method, run_name in (("ours", parent), ("no_expansion", parent + "-NOEXP")):
            source = panel["sources"][method]
            require(source["run"] == run_name
                    and source["summary"]["sha256"] == sources[run_name]["sha256"]
                    and source["provenance"]["sha256"] == training[run_name]["provenance_sha256"]
                    and source["checkpoint"] in training[run_name]["checkpoint_hashes"],
                    "REPORT-QUAL-A source differs from a certified full run")
        examples = panel["examples"]
        require(len(examples) == 5 and len({e["question_id"] for e in examples}) == 5,
                "REPORT-QUAL-A needs exactly five distinct ordered examples per panel")
        rows = []
        for example in examples:
            require(isinstance(example["question"], str) and example["question"]
                    and isinstance(example["native_answer_labels"], dict)
                    and set(example["predictions"]) == {"ours", "no_expansion"}
                    and all(isinstance(v, str) for v in example["predictions"].values()),
                    "REPORT-QUAL-A question, labels or actual answers missing")
            image_id = example["image_id"]
            require(re.fullmatch(r"COCO_(train2014|val2014)_[0-9]{12}", image_id) is not None,
                    "REPORT-QUAL-A image identity differs")
            expected_url = f'http://images.cocodataset.org/{image_id.split("_")[1]}/{image_id}.jpg'
            require(example["image_url"] == expected_url, "REPORT-QUAL-A image URL differs")
            rows.append([example["question_id"], f'[{image_id}]({expected_url})', example["question"],
                         json.dumps(example["native_answer_labels"], sort_keys=True),
                         example["predictions"]["ours"], example["predictions"]["no_expansion"]])
        parts.extend([f"### {name} / {task}\n",
                      table(["Question ID", "Image", "Question", "Native soft answer labels", "Ours", "No expansion"], rows)])
    parts.append(f'Recovered evidence: `{paths[0].relative_to(directory)}`, SHA-256 `{hashlib.sha256(raw).hexdigest()}`.\n')
    return "\n".join(parts)


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="recursively search recovered collector JSON (A uses *summary*.json)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("A", "B", "C", "D", "all"), default="all",
                        help="all requires the complete approved campaign; a letter is intermediate")
    args = parser.parse_args(argv)
    selected = ("A", "B", "C", "D") if args.protocol == "all" else (args.protocol,)
    label = args.protocol.upper()
    try:
        require(args.protocol == "all" or args.output.name != "ours-results.md",
                "ours-results.md is reserved for complete --protocol all evidence")
        parts, counts = [], []
        if args.protocol == "all":
            parts.append("# Ours — complete A/B/C/D paper-protocol campaign\n\n"
                         "Recovered full evidence only; paper-reported values are separate from measured "
                         "repro/ours rows. Protocol-specific scorers and forgetting definitions are never pooled.\n")
        for protocol in selected:
            if protocol == "A":
                training, evaluations, sources, ignored_smoke = load_summaries(args.input)
                validate_all(training, evaluations)
                text = render_report(training, evaluations, sources, ignored_smoke)
                text += _render_a_qualitative(args.input, training, sources, args.protocol == "all")
                if args.protocol == "all":
                    text = text.replace("# Ours — Protocol A (Phase 2.5)", "## Protocol A", 1)
                parts.append(text)
                counts.append(f"{len(training)} training + {len(evaluations)} evaluation runs")
            else:
                from ours_campaign_tables import render_protocol
                text = render_protocol(args.input, protocol, sys.modules[__name__])
                title = (f"## Protocol {protocol}" if args.protocol == "all" else
                         f"# Ours — Protocol {protocol} (intermediate; not an A/B/C/D completion claim)")
                parts.extend([title + "\n", text])
                counts.append(f"{protocol} complete collector inventory")
        atomic_write(args.output, "\n".join(parts))
    except (EvidenceError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"PROTOCOL_{label}_TABLES_FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"PROTOCOL_{label}_TABLES_PASS: {'; '.join(counts)}; {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
