#!/usr/bin/env python3
"""Reconstruct the frozen backbone and strictly reload a bank in a new process."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from ours_protocol import authenticate_readiness, require, selected_ids, sha256
from run_ours_vlt5 import configure, runtime_report, write_evaluation_report


def build_evaluator(ready, provenance, output):
    configure(ready, output)
    import torch
    import torch.distributed as dist
    from ours_vlt5 import parse_ours_args
    import param
    flags = provenance["native_train_argv"][1:]
    ours_args, native = parse_ours_args(flags)
    sys.argv = [provenance["profile"]["module"], *native]
    args = param.parse_args()
    args.gpu = int(os.environ["LOCAL_RANK"])
    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.run_name = "ours-strict-reload"
    torch.cuda.set_device(args.gpu)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    entry = importlib.import_module(provenance["profile"]["module"])
    trainer = entry.build_trainer(args, ours_args, train=False)
    require(list(trainer.task_list) == provenance["profile"]["tasks"], "Reconstructed task order differs")
    return trainer


def check_coverage(result, ready, config, tasks, subset="all"):
    for task in tasks:
        expected = [str(qid) for qid in selected_ids(ready, task, subset, config["fold"], config["scope"])]
        actual = result["question_ids"][task]
        require(actual == expected, "Ordered question coverage differs: " + task)
        require(all(qid in result["predictions"] for qid in actual), "Missing predictions: " + task)


def last_training_row(provenance, split):
    index = len(provenance["profile"]["tasks"]) - 1
    rows = [row for row in provenance["evaluation_rows"]
            if row["args"] and row["args"][0] == index and row["kwargs"].get("split", "test") == split
            and row["kwargs"].get("variant", "native") == "native"]
    require(len(rows) == 1, "Need exactly one observed final training row for " + split)
    return rows[0]["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.run = options.run.resolve(strict=True)
    options.output = options.output.resolve()
    from run_scot_initialization_control import require_worker
    require_worker()
    ready = authenticate_readiness(options.readiness)
    provenance = json.loads((options.run / "provenance.json").read_text())
    require(provenance.get("ok") is True, "Training failed")
    options.output.mkdir(parents=True, exist_ok=False)
    report = {"argv": list(sys.argv), "started_at": time.time(), "ok": False, "role": "reload",
              "training_provenance_sha256": sha256(options.run / "provenance.json")}
    trainer = None
    seconds = 0.0
    questions = 0
    import torch
    original_autocast = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: original_autocast(*a, **{**kw, "dtype": torch.bfloat16})
    try:
        configure(ready, options.output)
        report.update(runtime_report(ready, provenance["profile"]))
        torch.cuda.reset_peak_memory_stats()
        trainer = build_evaluator(ready, provenance, options.output)
        checkpoint = options.run / "snap/ours_final.pth"
        trainer.load_stage(checkpoint)
        config = provenance["profile"]
        splits = ("test", "val") if config["eval_split"] == "both" else (config["eval_split"],)
        results = {}
        for split in splits:
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = trainer.evaluate_stage(len(config["tasks"]) - 1, split=split)
            torch.cuda.synchronize()
            seconds += time.perf_counter() - started
            questions += sum(len(ids) for ids in result["question_ids"].values())
            expected = last_training_row(provenance, split)
            for key in ("scores", "scores_comp", "scores_noncomp", "predictions", "routing", "question_ids"):
                require(result.get(key) == expected.get(key), "Strict reload differs: " + split + "/" + key)
            if split == "test":
                check_coverage(result, ready, config, config["tasks"])
            results[split] = result
        report.update(ok=True, exact=True, checkpoint_sha256=sha256(checkpoint), results=results,
                      ended_at=time.time())
    except BaseException:
        report.update(ok=False, traceback=traceback.format_exc())
        raise
    finally:
        torch.cuda.amp.autocast = original_autocast
        write_evaluation_report(options.output, "reload.json", report, trainer, seconds, questions)
    print("RELOAD_PASS exact", flush=True)


if __name__ == "__main__":
    main()
