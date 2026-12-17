#!/usr/bin/env python3
"""Validate Protocol A evaluation evidence and emit CPU-only compact metrics.

Inputs are an evaluation.json and its successful training summary, not GPU
checkpoints. Transfer matrices retain unseen-task scores, while metrics use
only their lower triangle. Smoke evidence remains explicitly diagnostic.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

from ours_protocol import require, sha256
from run_ours_vlt5 import dump

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ours_core.metrics import ap_forget_bwt_max


VARIANTS = ("native", "oracle", "image", "question", "random", "uniform")
SIX_TYPES = ("q_location", "q_count", "q_action", "q_color", "q_type", "q_subcategory")
RESOURCES = ("stored_parameters", "trainable_parameters", "router_memory_bytes",
             "wall_seconds", "peak_allocated", "peak_reserved",
             "mean_train_step_seconds", "evaluation_ms_per_question")
SCORE_KEYS = {"all": "scores", "novel": "scores_comp", "seen": "scores_noncomp"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def load_json(path):
    with Path(path).open() as handle:
        return json.load(handle, object_pairs_hook=unique_object)


def finite_number(value, context):
    require(type(value) in (int, float) and math.isfinite(value),
            context + " must be a finite number")
    return value


def valid_hash(value, context):
    require(isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value),
            context + " must be a SHA-256 digest")
    return value


def score_row(row, expected, context):
    require(isinstance(row, dict) and set(row) == set(expected),
            context + ": incomplete or unexpected task keys")
    for task, score in row.items():
        finite_number(score, context + "/" + task)


def matrix_metrics(matrix, tasks, supplementary=False):
    # Metrics deliberately exclude future tasks, but the returned evidence does not.
    triangle = {stage: {task: matrix[stage][task] for task in tasks[:index + 1]}
                for index, stage in enumerate(tasks)}
    metrics = ap_forget_bwt_max(triangle, tasks)
    metrics["per_task_BWT"] = {
        task: matrix[tasks[-1]][task] - matrix[task][task] for task in tasks[:-1]}
    if supplementary:
        require(set(SIX_TYPES).issubset(matrix[tasks[-1]]),
                "Missing supplementary VQA composition types")
        metrics["supplementary_6type_AP"] = sum(
            matrix[tasks[-1]][task] for task in SIX_TYPES) / len(SIX_TYPES)
    return metrics


def training_evidence(summary, evaluation):
    require(isinstance(summary, dict) and summary.get("ok") is True,
            "Training summary did not pass")
    runs = summary["runs"]
    require(isinstance(runs, list) and runs, "Training summary has no runs")
    digest = valid_hash(evaluation["training_provenance_sha256"], "Training provenance")
    matches = [run for run in runs if run.get("provenance_sha256") == digest]
    require(len(matches) == 1, "Missing or ambiguous linked training provenance")
    training = matches[0]
    require(training.get("ok") is True and training.get("reload_exact") is True
            and training.get("frozen_experts_unchanged") is True,
            "Linked training/reload/frozen-expert checks did not pass")
    config = evaluation["profile"]
    require(config == training["profile"], "Evaluation/training profiles differ")
    require(config["scope"] in ("smoke", "full"), "Unknown evaluation scope")
    diagnostic = config["scope"] == "smoke"
    require(evaluation.get("diagnostic_only") is diagnostic
            and training.get("diagnostic_only") is diagnostic,
            "Diagnostic scope labels disagree")
    dataset = config["dataset"]
    require(dataset in ("vqav2", "nextqa"), "Unknown Protocol A dataset")
    require(type(config["has_composition"]) is bool, "Invalid composition flag")
    protocol = dataset + ("-composition" if config["has_composition"] else "-standard")
    require(config["protocol"] == protocol, "Dataset/protocol mismatch")
    require(config["eval_split"] in ("test", "both") and config["lr"] == 1e-4,
            "Evaluation requires main-LR test training, not LR validation")
    require(config["mode"] == "expand", "Approved evaluation runs require expanding banks")
    tasks = config["tasks"]
    require(isinstance(tasks, list) and all(isinstance(task, str) and task for task in tasks),
            "Tasks must be an ordered string list")
    require(len(tasks) == (10 if dataset == "vqav2" else 8) and len(set(tasks)) == len(tasks),
            "Incomplete or duplicate Protocol A tasks")
    require(config["router_memory"] == (500 if dataset == "vqav2" else 62),
            "Unapproved full router memory")
    labels = ("all", "novel", "seen") if config["has_composition"] else ("all",)
    matrices = training["matrices"]["test"]
    require(set(matrices) == set(labels), "Training matrix subsets differ")
    require(set(training["metrics"]["test"]) == set(labels), "Training metric subsets differ")
    for label in labels:
        matrix = matrices[label]
        require(isinstance(matrix, dict) and list(matrix) == tasks,
                "Incomplete or unordered training stages: " + label)
        for index, stage in enumerate(tasks):
            expected = tasks[:index + 1] if label == "all" else tasks[1:index + 1]
            score_row(matrix[stage], expected, "Training/" + label + "/" + stage)
        kept = tasks if label == "all" else tasks[1:]
        calculated = matrix_metrics(matrix, kept, label != "all" and dataset == "vqav2")
        require(training["metrics"]["test"][label] == calculated,
                "Training metrics disagree with matrices: " + label)
    inventory = training["checkpoint_hashes"]
    require(isinstance(inventory, list) and len(inventory) == len(tasks) + 1,
            "Incomplete training checkpoint inventory")
    checkpoints = {}
    for checkpoint in inventory:
        name = Path(checkpoint["path"]).name
        require(name not in checkpoints, "Duplicate training checkpoint: " + name)
        checkpoints[name] = valid_hash(checkpoint["sha256"], "Checkpoint " + name)
    names = [f"ours_stage_{index:02d}_{task}.pth" for index, task in enumerate(tasks)]
    require(set(checkpoints) == set(names + ["ours_final.pth"]),
            "Unexpected training checkpoint inventory")
    return training, [checkpoints[name] for name in names]


def routing_evidence(result, row, tasks, evaluated, coverage):
    index = row["stage"]
    variant = row["variant"]
    question_ids = result["question_ids"]
    routing = result["routing"]
    require(isinstance(question_ids, dict) and set(question_ids) == set(evaluated),
            "Question coverage task keys differ")
    require(isinstance(routing, dict) and set(routing) == set(evaluated),
            "Routing task keys differ")
    all_ids = set()
    correct = total = 0
    allowed = {"-1"} if variant == "uniform" else {str(expert) for expert in range(index + 1)}
    for task in evaluated:
        ids = question_ids[task]
        require(isinstance(ids, list) and ids
                and all(isinstance(qid, str) and qid for qid in ids),
                "Empty or malformed ordered question IDs: " + task)
        require(len(set(ids)) == len(ids), "Duplicate question IDs: " + task)
        if task in coverage:
            require(ids == coverage[task], "Ordered question coverage changed: " + task)
        else:
            coverage[task] = ids
        all_ids.update(ids)
        counts = routing[task]
        require(isinstance(counts, dict) and counts and set(counts).issubset(allowed),
                "Routing expert outside stage/variant boundaries: " + task)
        require(all(type(count) is int and count >= 0 for count in counts.values()),
                "Routing counts must be nonnegative integers: " + task)
        require(sum(counts.values()) == len(ids), "Routing/question totals differ: " + task)
        total += len(ids)
        correct += counts.get(str(tasks.index(task)), 0)
    predictions = result["predictions"]
    require(isinstance(predictions, dict) and set(predictions) == all_ids,
            "Predictions do not exactly cover the evaluated question IDs")
    require(all(isinstance(answer, str) for answer in predictions.values()),
            "Predictions must contain answer strings")
    accuracy = correct / total
    finite_number(row["routing_accuracy"], "Routing accuracy")
    require(row["routing_accuracy"] == accuracy, "Reported routing accuracy differs from counts")
    if variant == "oracle":
        require(accuracy == 1.0, "Oracle routing must be exact")
    return accuracy


def summarize(evaluation_path, training_path, run_id):
    evaluation = load_json(evaluation_path)
    require(isinstance(evaluation, dict) and evaluation.get("ok") is True,
            "Evaluation did not pass")
    require(evaluation.get("role") == "evaluation", "Input is not an evaluation report")
    require(isinstance(run_id, str) and run_id.strip() == run_id and run_id,
            "Run ID must be nonempty")
    training, checkpoints = training_evidence(load_json(training_path), evaluation)
    config = evaluation["profile"]
    tasks = config["tasks"]
    mode = evaluation["mode"]
    require(mode in ("transfer", "routing", "memory"), "Unknown evaluation mode")
    limits = [100, 200, 300, 400, 500] if config["dataset"] == "vqav2" else [12, 25, 37, 50, 62]
    combinations = ([(variant, None) for variant in VARIANTS] if mode == "routing" else
                    [("native", limit) for limit in limits] if mode == "memory" else [("native", None)])
    labels = ("all", "novel", "seen") if config["has_composition"] else ("all",)
    series = {pair: {"variant": pair[0], "limit": pair[1], "metrics": {},
                     "matrices": {label: {} for label in labels},
                     "routing_accuracy_by_stage": [], "routing_counts_by_stage": []}
              for pair in combinations}
    rows = evaluation["rows"]
    require(isinstance(rows, list) and len(rows) == len(tasks) * len(combinations),
            "Incomplete evaluation row count")
    observed = set()
    coverage = {}
    previous_stage = -1
    for row in rows:
        index = row["stage"]
        require(type(index) is int and 0 <= index < len(tasks), "Invalid evaluation stage")
        require(index >= previous_stage, "Evaluation stages are not ordered")
        previous_stage = index
        require(row["task"] == tasks[index], "Stage task differs from ordered profile")
        require(isinstance(row["variant"], str)
                and (row["limit"] is None or type(row["limit"]) is int),
                "Invalid evaluation variant/limit types")
        pair = (row["variant"], row["limit"])
        require(pair in series, "Unapproved evaluation variant/limit")
        identity = (index, *pair)
        require(identity not in observed, "Duplicate evaluation stage/variant/limit")
        observed.add(identity)
        require(row["checkpoint_sha256"] == checkpoints[index],
                "Evaluation checkpoint differs from training inventory")
        result = row["result"]
        require(type(result["stage_index"]) is int and result["stage_index"] == index
                and result["split"] == "test" and result["variant"] == pair[0],
                "Embedded result stage/split/variant differs")
        evaluated = tasks if mode == "transfer" else tasks[:index + 1]
        current = series[pair]
        for label, score_key in SCORE_KEYS.items():
            expected = evaluated if label == "all" else [task for task in evaluated if task != tasks[0]]
            if label not in labels:
                expected = []
            scores = result[score_key]
            score_row(scores, expected, f"Evaluation/{index}/{pair}/{label}")
            if label not in labels:
                continue
            current["matrices"][label][tasks[index]] = scores
            if pair[0] == "native" and pair[1] in (None, config["router_memory"]):
                for task, score in training["matrices"]["test"][label][tasks[index]].items():
                    require(scores[task] == score,
                            f"Native/full-memory score differs from training: {index}/{label}/{task}")
        accuracy = routing_evidence(result, row, tasks, evaluated, coverage)
        current["routing_accuracy_by_stage"].append(accuracy)
        current["routing_counts_by_stage"].append(result["routing"])
    require(observed == {(index, *pair) for index in range(len(tasks)) for pair in combinations},
            "Missing evaluation stages/variants/limits")
    for current in series.values():
        for label in labels:
            matrix = current["matrices"][label]
            require(list(matrix) == tasks, "Incomplete ordered evaluation matrix")
            kept = tasks if label == "all" else tasks[1:]
            current["metrics"][label] = matrix_metrics(
                matrix, kept, label != "all" and config["dataset"] == "vqav2")
    resources = {}
    for key in RESOURCES:
        value = evaluation[key]
        if value is not None:
            require(finite_number(value, key) >= 0, "Negative resource measurement: " + key)
        resources[key] = value
    return {"ok": True, "kind": "a_evaluation", "run": run_id, "profile": config,
            "diagnostic_only": config["scope"] == "smoke", "mode": mode,
            "training_provenance_sha256": evaluation["training_provenance_sha256"],
            "evaluation_sha256": sha256(evaluation_path), "series": list(series.values()),
            "resources": resources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # dump also uses exclusive creation, protecting against races and symlinks.
    require(not args.output.exists() and not args.output.is_symlink(),
            "Refusing to overwrite existing output: " + str(args.output))
    try:
        report = summarize(args.evaluation, args.training_summary, args.run_id)
    except Exception as error:
        dump(args.output, {"ok": False, "kind": "a_evaluation", "run": args.run_id,
                           "evaluation": str(args.evaluation),
                           "training_summary": str(args.training_summary),
                           "error": str(error), "traceback": traceback.format_exc()})
        raise
    dump(args.output, report)
    print("OURS_EVALUATION_SUMMARY_PASS", args.run_id, flush=True)


if __name__ == "__main__":
    main()
