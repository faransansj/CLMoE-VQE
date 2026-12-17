#!/usr/bin/env python3
"""Evaluate stage banks without training: transfer, routing and memory prefixes."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

from ours_protocol import authenticate_readiness, require, sha256
from reload_ours_vlt5 import build_evaluator, check_coverage
from run_ours_vlt5 import configure, runtime_report, write_evaluation_report


VARIANTS = ("native", "oracle", "image", "question", "random", "uniform")


def routing_accuracy(result, tasks):
    correct = total = 0
    for task, counts in result["routing"].items():
        total += sum(counts.values())
        correct += counts.get(str(tasks.index(task)), 0)
    return correct / total if total else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("transfer", "routing", "memory"), required=True)
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--limits", type=int, nargs="+")
    options = parser.parse_args()
    options.run = options.run.resolve(strict=True)
    options.output = options.output.resolve()
    from run_scot_initialization_control import require_worker
    require_worker()
    ready = authenticate_readiness(options.readiness)
    provenance = json.loads((options.run / "provenance.json").read_text())
    require(provenance.get("ok") is True, "Training did not pass")
    config = provenance["profile"]
    require(config["eval_split"] != "val", "Test ablations forbidden on validation-only LR runs")
    if options.mode == "memory":
        approved = [100, 200, 300, 400, 500] if ready["dataset"] == "vqav2" else [12, 25, 37, 50, 62]
        require(options.limits in (None, approved), "Unapproved memory sweep")
        limits = approved
    else:
        require(options.limits is None, "Memory limits only apply to memory sweeps")
        limits = [None]
    variants = options.variant or (list(VARIANTS) if options.mode == "routing" else ["native"])
    require(options.mode == "routing" or variants == ["native"], "Variants only apply to routing sweeps")
    options.output.mkdir(parents=True, exist_ok=False)
    report = {"argv": list(sys.argv), "started_at": time.time(), "ok": False,
              "role": "evaluation", "training_provenance_sha256": sha256(options.run / "provenance.json")}
    trainer = None
    seconds = 0.0
    questions = 0
    import torch
    original_autocast = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: original_autocast(*a, **{**kw, "dtype": torch.bfloat16})
    try:
        configure(ready, options.output)
        report.update(runtime_report(ready, config))
        torch.cuda.reset_peak_memory_stats()
        trainer = build_evaluator(ready, provenance, options.output)
        tasks = config["tasks"]
        rows = []
        for index, task in enumerate(tasks):
            paths = list((options.run / "snap").glob(f"ours_stage_{index:02d}_*.pth"))
            require(len(paths) == 1, "Missing/ambiguous stage checkpoint")
            for variant in variants:
                for limit in limits:
                    trainer.load_stage(paths[0])
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    result = trainer.evaluate_stage(index, split="test", variant=variant,
                                                    all_tasks=options.mode == "transfer", per_task_limit=limit)
                    torch.cuda.synchronize()
                    seconds += time.perf_counter() - started
                    questions += sum(len(ids) for ids in result["question_ids"].values())
                    evaluated = tasks if options.mode == "transfer" else tasks[:index + 1]
                    check_coverage(result, ready, config, evaluated)
                    if variant == "oracle":
                        require(routing_accuracy(result, tasks) == 1.0, "Oracle routing must be exact")
                    if variant == "native" and limit in (None, config["router_memory"]):
                        observed = [row["result"] for row in provenance["evaluation_rows"]
                                    if row["args"] and row["args"][0] == index
                                    and row["kwargs"].get("split", "test") == "test"
                                    and row["kwargs"].get("variant", "native") == "native"]
                        require(len(observed) == 1, "Missing native training stage evaluation")
                        for key in ("scores", "scores_comp", "scores_noncomp"):
                            for name, score in observed[0].get(key, {}).items():
                                require(result.get(key, {}).get(name) == score, "Native/sweep score differs from training")
                    rows.append({"stage": index, "task": task, "variant": variant, "limit": limit,
                                 "checkpoint_sha256": sha256(paths[0]), "routing_accuracy": routing_accuracy(result, tasks),
                                 "result": result})
        report.update(ok=True, mode=options.mode, rows=rows, ended_at=time.time())
    except BaseException:
        report.update(ok=False, traceback=traceback.format_exc())
        raise
    finally:
        torch.cuda.amp.autocast = original_autocast
        write_evaluation_report(options.output, "evaluation.json", report, trainer, seconds, questions)
    print("OURS_EVALUATION_PASS", options.mode, flush=True)


if __name__ == "__main__":
    main()
