#!/usr/bin/env python3
"""Run approved ours training inside single-rank torchrun with BF16 evidence."""
import argparse
import importlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from ours_protocol import (PROTOCOLS, authenticate_readiness, ours_config,
                           ours_flags, require, sha256)


def dump(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def configure(ready, output):
    code = Path(ready["code"])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", WANDB_MODE="offline",
                      PYTHONDONTWRITEBYTECODE="1")
    for name in ("HF_HOME", "TRANSFORMERS_CACHE", "MPLCONFIGDIR", "XDG_CACHE_HOME", "WANDB_DIR"):
        os.environ[name] = str(output / "runtime-cache" / name.lower())
    sys.dont_write_bytecode = True
    os.chdir(code)
    subdir = "src" if ready["dataset"] == "vqav2" else "nextqa"
    sys.path[:0] = [str(code / "VL-T5" / subdir), str(code / "VL-T5/src"), str(code)]
    if ready["dataset"] == "nextqa":
        from scot_protocol import configure_nextqa_resources
        configure_nextqa_resources(ready)


def runtime_report(ready, config):
    import torch
    import transformers
    require(torch.__version__ == "2.2.2+cu121" and transformers.__version__ == "4.30.2",
            "Require pinned torch2.2.2+cu121 transformers4.30.2")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "Require exactly one BF16-capable allocated GPU")
    return {"argv": list(sys.argv), "source_files_sha256": ready["files_sha256"],
            "source_patches": ready["sources"]["public"]["patches"],
            "model_files_sha256": ready["model_files_sha256"], "profile": config,
            "runtime_tools_sha256": {str(path.relative_to(Path(__file__).resolve().parents[1])): sha256(path)
                                     for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))},
            "python": platform.python_version(), "executable": sys.executable, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
            "env_freeze": sorted(f"{package.metadata['Name']}=={package.version}" for package in distributions()),
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "started_at": time.time(),
            "diagnostic_only": config["scope"] == "smoke"}


def write_evaluation_report(output, filename, report, trainer, seconds, questions):
    import torch
    report.update(ended_at=time.time(), peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(), mean_train_step_seconds=None,
                  evaluation_ms_per_question=1000 * seconds / questions if questions else None)
    report["wall_seconds"] = report["ended_at"] - report["started_at"]
    if trainer is not None:
        bank = trainer.bank
        report.update(trainable_parameters=sum(p.numel() for p in bank.trainable_parameters()),
                      stored_parameters=sum(bank.expert_parameter_count(e) for e in range(bank.num_experts)),
                      router_memory_bytes=trainer.router.memory_bytes())
    artifact = output / filename
    dump(artifact, report)
    provenance = {key: value for key, value in report.items() if key not in ("results", "rows")}
    provenance.update(result_artifact=filename, result_sha256=sha256(artifact))
    dump(output / "provenance.json", provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--fold")
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mode", choices=("expand", "no_expansion"), default="expand")
    parser.add_argument("--eval-split", choices=("test", "val", "both"), default="both")
    parser.add_argument("--task-order", choices=("native", "reverse"), default="native")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    from run_scot_initialization_control import require_worker
    require_worker()
    ready = authenticate_readiness(options.readiness)
    config = ours_config(ready, options.protocol, options.fold, options.scope,
                         options.lr, options.mode, options.eval_split, task_order=options.task_order)
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snap = output / "snap"
    snap.mkdir()
    import torch
    report = {"argv": list(sys.argv), "profile": config, "started_at": time.time(),
              "source_files_sha256": ready["files_sha256"],
              "model_files_sha256": ready["model_files_sha256"],
              "slurm_job_id": os.environ["SLURM_JOB_ID"], "status": "initializing",
              "evaluation_rows": [], "loss_calls": 0, "train_step_seconds": [], "checkpoint_writes": []}
    original_autocast = torch.cuda.amp.autocast
    original_save = torch.save
    trainer_holder = {}

    def autocast(*args, **kwargs):
        require(not args and kwargs.get("enabled", True), "Unexpected native autocast override")
        return original_autocast(**{**kwargs, "dtype": torch.bfloat16})

    def save(value, path, *args, **kwargs):
        path = Path(path)
        require(path.parent.resolve() == snap and not path.exists(), "Unexpected or overwritten checkpoint")
        require(path.name.startswith("ours_stage_") or path.name == "ours_final.pth", "Non-ours checkpoint")
        result = original_save(value, path, *args, **kwargs)
        report["checkpoint_writes"].append({"path": str(path), "sha256": sha256(path)})
        return result

    try:
        configure(ready, output)
        report.update(runtime_report(ready, config))
        report["status"] = "running"
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.amp.autocast = autocast
        entry = importlib.import_module(config["module"])
        build = entry.build_trainer

        def build_observed(*args, **kwargs):
            trainer = build(*args, **kwargs)
            require(list(trainer.task_list) == config["tasks"], "Trainer task order differs from profile")
            trainer_holder["trainer"] = trainer
            model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            step = model.train_step
            evaluate = trainer.evaluate_stage

            def step_observed(*a, **kw):
                require(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16,
                        "Training forward must use actual BF16 autocast")
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = step(*a, **kw)
                torch.cuda.synchronize()
                report["train_step_seconds"].append(time.perf_counter() - start)
                losses = [value for key, value in result.items() if key.startswith("loss")]
                require(losses and all(torch.is_tensor(value) and torch.isfinite(value).all() for value in losses),
                        "Missing/nonfinite native training loss")
                report["loss_calls"] += 1
                return result

            def evaluate_observed(*a, **kw):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = evaluate(*a, **kw)
                torch.cuda.synchronize()
                report["evaluation_rows"].append({"args": list(a), "kwargs": kw, "result": result,
                                                  "seconds": time.perf_counter() - start})
                return result

            model.train_step = step_observed
            trainer.evaluate_stage = evaluate_observed
            return trainer

        entry.build_trainer = build_observed
        torch.save = save
        sys.argv = [config["module"], *ours_flags(config, snap)]
        report["native_train_argv"] = list(sys.argv)
        entry.main()
        trainer = trainer_holder["trainer"]
        bank = trainer.bank
        expected = len(config["tasks"])
        require(len(list(snap.glob("ours_stage_*.pth"))) == expected and (snap / "ours_final.pth").is_file(),
                "Incomplete stage checkpoint set")
        require(report["loss_calls"] > 0 and report["evaluation_rows"], "Training/evaluation was not observed")
        report.update(status="completed", ok=True, trainable_parameters=sum(p.numel() for p in bank.trainable_parameters()),
                      stored_parameters=sum(bank.expert_parameter_count(e) for e in range(bank.num_experts)),
                      router_memory_bytes=trainer.router.memory_bytes())
    except BaseException:
        report.update(ok=False, status="failed", traceback=traceback.format_exc())
        raise
    finally:
        torch.save = original_save
        torch.cuda.amp.autocast = original_autocast
        report.update(ended_at=time.time(), peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved())
        durations = report.pop("train_step_seconds")
        report["mean_train_forward_seconds"] = sum(durations) / len(durations) if durations else None
        trainer = trainer_holder.get("trainer")
        step_times = getattr(trainer, "train_step_seconds", [])
        report["mean_train_step_seconds"] = sum(step_times) / len(step_times) if step_times else None
        report["wall_seconds"] = report["ended_at"] - report["started_at"]
        cells = sum(sum(len(ids) for ids in row["result"]["question_ids"].values()) for row in report["evaluation_rows"])
        report["evaluation_ms_per_question"] = 1000 * sum(row["seconds"] for row in report["evaluation_rows"]) / cells if cells else None
        report["json_artifacts_sha256"] = {path.name: sha256(path) for path in sorted(snap.glob("*.json"))}
        dump(output / "provenance.json", report)


if __name__ == "__main__":
    main()
