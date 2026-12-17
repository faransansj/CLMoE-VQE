#!/usr/bin/env python3
"""Observe approved pretrained-preserving BF16 SCoT protocols under single-rank torchrun.

Run in the pinned SLURM runtime, with an explicitly new output directory. Smoke is
VQAv2-only diagnostic execution, never a substitute for uncapped full execution.
Native trainers own training, consolidation, prediction, and scoring; this runner
only authenticates inputs and observes those execution boundaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_scot_predictions import json_value, load_json, require, sha256
from run_scot_initialization_control import (
    ENVIRONMENT, load_amp_observer, pretrained_proof, progress, require_worker,
    save_json, state_digest,
)
from scot_protocol import authenticate_readiness, configure_nextqa_resources, matrix_metrics, native_flags
from scot_ablation import EXPERIMENTS, consolidation_control, profile_for_experiment

KIND = "SCoT-protocol-training"
MATRIX_NAMES = {"all": "results_matrix.json", "novel": "results_matrix_comp.json",
                "seen": "results_matrix_noncomp.json"}


def protect_output(output, readiness, ready, *, dc1=True):
    """Check resolved destinations before creating anything, including symlink parents."""
    protected = [readiness.parent, Path(ready["datasets"]), Path(ready["model"])]
    protected.extend(Path(item["code"]) for item in ready["sources"].values())
    if dc1:
        protected.extend(Path(value) for value in ready["original_control"].values())
    protected.extend(Path(value).parent for value in ready["inputs"])
    for source in protected:
        source = source.resolve(strict=True)
        require(not output.is_relative_to(source) and not source.is_relative_to(output),
                f"Output overlaps immutable input: {source}")
    require(not os.path.lexists(output), f"Output already exists: {output}")


def input_stats(ready):
    paths = {Path(name) for name in ready["inputs"]}
    paths.update(Path(ready["model"]) / name for name in ready["model_files_sha256"])
    for source in ready["sources"].values():
        paths.update(Path(source["code"]) / name for name in source["files_sha256"])
        paths.update(Path(patch["path"]) for patch in source["patches"])
    result = {}
    for path in sorted(paths):
        stat = path.stat()
        result[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                             "device": stat.st_dev, "inode": stat.st_ino}
    return result


def expected_checkpoints(tasks):
    names = ["initial_weights.pth"]
    for index, task in enumerate(tasks):
        names.extend([f"{task}_LAST.pth", "final_model_tv.pth" if index == len(tasks)-1 else f"{task}_ft.pth"])
    return names


def enforce_args(args, config, snap, code, normalized=False):
    actual = json_value(vars(args))
    fixed = {key: config[key] for key in
             ("epochs", "train_topk", "valid_topk", "seed", "m_size", "comp_cate")}
    fixed.update(batch_size=80, valid_batch_size=100, optim="adamw", lr=1e-4,
                 warmup_ratio=0.1, clip_grad_norm=5, num_workers=4, num_beams=5,
                 fp16=True, memory=config.get("memory", True), now_train=True, distributed=True,
                 multiGPU=True, from_scratch=False, output=str(snap))
    if config["dataset"] == "vqav2":
        fixed.update(train="karpathy_train", valid="karpathy_val", test="karpathy_test")
    else:
        fixed.update(ifseed=True, proto_beta=0.5, proto_alpha=0.3,
                     gradient_accumulation_steps=1)
    differences = {key: {"expected": value, "actual": actual.get(key)}
                   for key, value in fixed.items() if actual.get(key) != value}
    require(not differences, f"Native execution arguments changed: {differences}")
    require(args.load is None and args.checkpoint == "None", "Native execution must not resume")
    backbone = Path(args.backbone)
    require((backbone if backbone.is_absolute() else code / backbone).resolve(strict=True)
            == (code / "models/t5-base").resolve(strict=True), "Backbone differs from authenticated model")
    if not normalized:
        require(args.backbone == "models/t5-base", "Unexpected parsed backbone override")
    require(getattr(args, "local_rank", 0) == 0, "Native local rank is not zero")
    return actual


class BoundaryLog:
    """Forward native text unchanged, recording only native group/consolidation lines."""
    def __init__(self, stream, output, report):
        self.stream, self.output, self.report = stream, output, report
        self.pending = ""

    def write(self, text):
        result = self.stream.write(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.observe(line)
        return result

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def observe(self, line):
        line = line.strip()
        event = None
        if line.startswith(("SCOT_GROUP_", "SCOT_CONSOLIDATION_")):
            event = {"kind": line.split()[0], **dict(re.findall(r"(\w+)=([^\s]+)", line))}
        else:
            match = re.fullmatch(r"-+\s*Training the cate group\s+(\S+)\s+of task\s+(\S+?)\s*-+", line)
            if match:
                event = {"kind": "native_group_begin", "group": match[1], "task": match[2]}
            elif line.startswith("[CONSOLIDATE]"):
                event = {"kind": "native_consolidation_begin" if " begin" in line else "native_consolidation_end",
                         **dict(re.findall(r"(\w+)=([^\s]+)", line))}
            elif line.startswith("[STAGE]"):
                event = {"kind": "native_stage_groups"}
        if event is not None:
            event["line"] = line
            self.report["native_boundaries"].append(event)
            progress(self.output, "native_boundary", **event)


def validate_boundaries(report, config, groups):
    tasks = config["tasks"]
    expected = Counter((task, group) for index, task in enumerate(tasks) for group in groups
                       if not config["has_composition"] or index == 0 or group != config["fold"])
    events = report["native_boundaries"]
    starts = [item for item in events if item["kind"] in ("SCOT_GROUP_BEGIN", "native_group_begin")]
    require(Counter((item["task"], item["group"]) for item in starts) == expected,
            "Native group segments differ from the fixed training protocol")
    require(len(starts) == config["expected_group_segments"], "Native group segment count differs")
    report["group_segments"] = starts
    report["group_segment_count"] = len(starts)
    if config["module"] == "vqacl_comp_tv":
        ends = [item for item in events if item["kind"] == "SCOT_GROUP_END"]
        skips = [item for item in events if item["kind"] == "SCOT_GROUP_SKIP"]
        require(Counter((item["task"], item["group"]) for item in ends) == expected,
                "Composition group ends differ from starts")
        require([(item["task"], item["group"]) for item in ends]
                == [(item["task"], item["group"]) for item in starts], "Composition group completion order differs")
        require(all(int(item["epochs"]) == config["epochs"] for item in starts + ends),
                "Native group epoch budget differs")
        require(Counter((item["task"], item["group"]) for item in skips)
                == Counter((task, config["fold"]) for task in tasks[1:]), "Composition holdout skips differ")
    if config["module"] != "vqacl_tv":
        for suffix in ("begin", "end"):
            found = [item for item in events if item["kind"] in
                     (f"SCOT_CONSOLIDATION_{suffix.upper()}", f"native_consolidation_{suffix}")]
            require([item["task"] for item in found] == tasks,
                    f"Expected exactly one native consolidation {suffix} per task")


def run(options, report, ready, config, *, host=None):
    if host is None:
        require_worker()
        report["slurm_job_id"] = os.environ["SLURM_JOB_ID"]
    else:
        report["allocation"] = host.allocation()
    output, code = options.output, Path(ready["sources"][options.variant]["code"])
    snap = output / "snap"
    snap.mkdir()
    tasks = config["tasks"]
    flags = native_flags(config, snap)
    report.update(run=str(output), code=str(code), profile=config, tasks=tasks,
                  source_files_sha256=ready["sources"][options.variant]["files_sha256"],
                  source_patches=ready["sources"][options.variant]["patches"],
                  training_flags=flags, native_train_argv=[sys.executable, "-m", config["module"], *flags],
                  original_paper_reproduction=False,
                  diagnostic_only=config["scope"] == "smoke", native_boundaries=[], checkpoint_writes=[],
                  precision_policy={"native_fp16_flag": "legacy AMP enable gate",
                                    "persistent_grad_scaler": "unchanged",
                                    "inference_autocast": "unchanged native behavior"})
    if host is None:
        original = ready["original_control"]
        original_ready = load_json(Path(original["workspace"]) / "readiness.json")
        manifest_path = Path(original["checkpoint_stage"]) / "bundle" / options.variant / "manifest.json"
        report["original_training_stage"] = original_ready["paths"]["training_stage"]
    else:
        manifest_path = Path(ready["public_manifest"])
        report["reference_sha256"] = ready["reference_sha256"]
    manifest = load_json(manifest_path)
    # The readiness authentication already pins this original export and its manifest.
    report["original_manifest_sha256"] = sha256(manifest_path)
    report["original_readiness_sha256"] = ready["original_readiness_sha256"]
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ENVIRONMENT:
        os.environ[name] = manifest["environment"][name]
    for name, suffix in (("HF_HOME", "hf"), ("TRANSFORMERS_CACHE", "transformers"),
                         ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"), ("WANDB_DIR", "wandb")):
        os.environ[name] = str(output / "runtime-cache" / suffix)
    os.chdir(code)
    sys.path[:0] = [str(code / config["code_subdir"]), str(code)]
    import torch
    import transformers
    require(torch.__version__ == "2.2.2+cu121" and transformers.__version__ == "4.30.2",
            "Require pinned torch 2.2.2+cu121 and transformers 4.30.2")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "Require one visible BF16-capable GPU")
    report["runtime"] = {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}
    if config["dataset"] == "nextqa":
        report["runtime"]["nextqa_packages"] = configure_nextqa_resources(ready)
    import param
    from trainer_base import TrainerBase
    if config["dataset"] == "vqav2":
        from Question_type import All_task as native_tasks
    else:
        from Question_type_nextqa import All_Q as native_tasks
    require(list(native_tasks) == tasks, "Native task order differs from readiness")
    expected_names = expected_checkpoints(tasks)
    completed_stages = set()
    captured = {}
    losses = {"calls": 0, "finite": True}
    update = {"actual_optimizer_calls": 0, "finite_changed_update_observed": False,
              "finite_gradient_checked_updates": 0, "all_applied_gradients_finite": True}
    report.update(loss_observation=losses, optimizer_update=update,
                  autocast_observation={"dtype": "torch.bfloat16", "calls": 0, "contexts": 0})
    original_parse, original_create = param.parse_args, TrainerBase.create_model
    original_save, original_dump = torch.save, json.dump
    original_autocast = torch.cuda.amp.autocast

    def bf16_autocast(*args, **kwargs):
        require(not args and kwargs.get("dtype", torch.bfloat16) == torch.bfloat16
                and kwargs.get("enabled", True), "Unexpected native autocast override")
        report["autocast_observation"]["contexts"] += 1
        return original_autocast(**{**kwargs, "dtype": torch.bfloat16})

    def parse_args(*args, **kwargs):
        parsed = original_parse(*args, **kwargs)
        require("parsed_args" not in report, "Native arguments parsed more than once")
        report["parsed_args"] = enforce_args(parsed, config, snap, code)
        save_json(output / "parsed-args.json", report["parsed_args"])
        progress(output, "parsed_args_authenticated", protocol=config["protocol"], scope=config["scope"])
        return parsed

    def cpu_snapshot(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu_snapshot(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(cpu_snapshot(item) for item in value)
        return value

    def create_model(trainer, *args, **kwargs):
        require("model" not in captured, "Unexpected second native model construction")
        report["trainer_args"] = enforce_args(trainer.args, config, snap, code, normalized=True)
        model = original_create(trainer, *args, **kwargs)
        captured["model"] = model
        original_step = model.train_step

        def train_step(*args, **kwargs):
            require(torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16,
                    "Every native training forward must use actual BF16 autocast")
            report["autocast_observation"]["calls"] += 1
            rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
            try:
                result = original_step(*args, **kwargs)
                found = False
                for key, value in result.items():
                    if key.startswith("loss"):
                        found = True
                        require(torch.is_tensor(value), f"Native {key} is not a loss tensor")
                        if not bool(torch.isfinite(value).all().item()):
                            losses["finite"] = False
                            raise FloatingPointError(f"Nonfinite native {key}")
                require(found, "Native training forward returned no loss")
            except BaseException as error:
                path = output / "failed-forward.pt"
                original_save({"model": cpu_snapshot(model.state_dict()), "config": model.config.to_dict(),
                               "training": model.training, "args": cpu_snapshot(args), "kwargs": cpu_snapshot(kwargs),
                               "rng_before_forward": rng, "autocast_enabled": torch.is_autocast_enabled(),
                               "autocast_dtype": str(torch.get_autocast_gpu_dtype()),
                               "completed_finite_calls": losses["calls"],
                               "error": f"{type(error).__name__}: {error}"}, path)
                report["failed_forward"] = {"path": str(path), "sha256": sha256(path),
                                             "boundary": "forward, before backward or optimizer update"}
                raise
            losses["calls"] += 1
            return result

        model.train_step = train_step
        return model

    def save(state, path, *args, **kwargs):
        require(isinstance(path, (str, os.PathLike)), "Untracked native checkpoint file handle")
        destination = Path(path).resolve()
        index = len(report["checkpoint_writes"])
        require(destination.parent == snap and index < len(expected_names)
                and destination.name == expected_names[index], f"Unexpected checkpoint write/order: {destination}")
        require(not os.path.lexists(destination), f"Native checkpoint overwrite denied: {destination}")
        if destination.name == "initial_weights.pth":
            require(update["actual_optimizer_calls"] == 0 and losses["calls"] == 0,
                    "Initial checkpoint must precede training")
            proof = pretrained_proof(torch, captured["model"], Path(ready["model"]))
            proof["native_initial_checkpoint_state_sha256"] = state_digest(state)
            prefixed = all(name.startswith("module.") for name in state)
            canonical = {name[7:] if prefixed else name: value for name, value in state.items()}
            proof["native_initial_checkpoint_prefix"] = "module." if prefixed else ""
            proof["canonical_initial_checkpoint_state_sha256"] = state_digest(canonical)
            require(proof["canonical_initial_checkpoint_state_sha256"] == proof["model_state_sha256_before_training"],
                    "Initial native checkpoint differs from proved pretrained model")
            report["initialization"] = proof
            save_json(output / "initialization-proof.json", proof)
            progress(output, "initialization_proven", all_pretrained_tensors_preserved=True)
        result = original_save(state, path, *args, **kwargs)
        entry = {"name": destination.name, "ordinal": index, "sha256": sha256(destination),
                 "actual_optimizer_calls": update["actual_optimizer_calls"]}
        report["checkpoint_writes"].append(entry)
        progress(output, "native_checkpoint_saved", **entry)
        return result

    def dump(value, handle, *args, **kwargs):
        result = original_dump(value, handle, *args, **kwargs)
        name = getattr(handle, "name", None)
        if isinstance(name, (str, os.PathLike)) and Path(name).resolve() == snap / MATRIX_NAMES["all"]:
            for index, task in enumerate(tasks):
                if task not in completed_stages and set(value.get(task, {})) == set(tasks[:index+1]):
                    completed_stages.add(task)
                    progress(output, "native_stage_completed", stage=task, stage_index=index, scores=value[task])
        return result

    def before_update(optimizer, args, kwargs):
        require("initialization" in report, "Optimizer ran before pretrained preservation proof")
        gradients = [parameter.grad for group in optimizer.param_groups for parameter in group["params"]
                     if parameter.grad is not None]
        finite = bool(gradients) and all(torch.isfinite(gradient).all().item() for gradient in gradients)
        update["all_applied_gradients_finite"] = update["all_applied_gradients_finite"] and finite
        require(finite, "Actual optimizer update has missing/nonfinite gradients")
        update["finite_gradient_checked_updates"] += 1
        if not update["finite_changed_update_observed"]:
            captured["before_update_hash"] = state_digest(captured["model"].state_dict())
            update.setdefault("model_sha256_before_first_actual_update", captured["before_update_hash"])

    def after_update(optimizer, args, kwargs):
        update["actual_optimizer_calls"] += 1
        if update["finite_changed_update_observed"]:
            return
        state = captured["model"].state_dict()
        require(all(not value.is_floating_point() or torch.isfinite(value).all().item() for value in state.values()),
                "Actual update produced nonfinite model tensors")
        require(all(torch.isfinite(parameter).all().item() for group in optimizer.param_groups for parameter in group["params"]),
                "Actual update produced nonfinite optimizer parameters")
        after = state_digest(state)
        if after != captured["before_update_hash"]:
            update.update(finite_changed_update_observed=True, optimizer_parameters_finite=True,
                          changed_at_optimizer_call=update["actual_optimizer_calls"],
                          model_sha256_before_changed_update=captured["before_update_hash"],
                          model_sha256_after_changed_update=after)
            save_json(output / "optimizer-update-proof.json", update)
            progress(output, "first_finite_changed_update", optimizer_call=update["actual_optimizer_calls"])

    observer, observer_path = load_amp_observer()
    report["amp_observer_sha256"] = sha256(observer_path)
    audit = observer.install_audit(torch, output / "amp-step-audit.jsonl", max_amp_steps=None)
    from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook
    pre_hook = register_optimizer_step_pre_hook(before_update)
    post_hook = register_optimizer_step_post_hook(after_update)
    param.parse_args, TrainerBase.create_model = parse_args, create_model
    torch.save, json.dump, torch.cuda.amp.autocast = save, dump, bf16_autocast
    old_argv = sys.argv
    completed = False
    controls = contextlib.nullcontext()
    if "experiment" in config:
        helper = Path(sys.modules[consolidation_control.__module__].__file__).resolve()
        report["ablation"] = {"experiment": config["experiment"], "helper_path": str(helper),
                              "helper_sha256": sha256(helper)}
        controls = consolidation_control(importlib.import_module("task_vector"), options.variant,
                                         config, report["ablation"])
    try:
        sys.argv = [config["module"], *flags]
        with controls, audit, contextlib.redirect_stdout(BoundaryLog(sys.stdout, output, report)):
            runpy.run_module(config["module"], run_name="__main__", alter_sys=True)
        completed = True
    finally:
        sys.argv = old_argv
        torch.cuda.amp.autocast = original_autocast
        param.parse_args, TrainerBase.create_model = original_parse, original_create
        torch.save, json.dump = original_save, original_dump
        pre_hook.remove()
        post_hook.remove()
        error = sys.exc_info()[1]
        report["amp_audit"] = audit.summary(native_completed=completed,
                                             error=f"{type(error).__name__}: {error}" if error else None)
        save_json(output / "amp-audit-summary.json", report["amp_audit"])
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if "ablation" in report:
        vectors = importlib.import_module("task_vector")
        layer_count = len({vectors.extract_layer_id(name) for name, value in captured["model"].state_dict().items()
                           if value.is_floating_point()})
        require(report["ablation"]["layer_calls"] == (len(tasks)-1)*layer_count,
                "Ablation did not govern every post-first-task layer consolidation")
        require(sha256(Path(report["ablation"]["helper_path"])) == report["ablation"]["helper_sha256"],
                "Ablation implementation changed during execution")
    require(update["finite_changed_update_observed"] and losses["calls"] > 0, "No finite changed optimizer update")
    require(audit.optimizer_steps == update["actual_optimizer_calls"] == update["finite_gradient_checked_updates"]
            and audit.scaler_instances == 1 and report["amp_audit"]["incomplete_amp_attempt"] is None,
            "Persistent AMP/applied-update accounting changed")
    require(audit.amp_attempts == losses["calls"] == report["autocast_observation"]["calls"]
            and audit.amp_attempts == audit.optimizer_steps + audit.skipped_steps,
            "Training forward/AMP attempt accounting differs")
    require([entry["name"] for entry in report["checkpoint_writes"]] == expected_names,
            "Native stage checkpoint inventory/order differs")
    require(completed_stages == set(tasks), "Missing native stage-completion matrix writes")
    validate_boundaries(report, config, ready["groups"])
    report["native_checkpoint_count"] = len(expected_names)
    report["consolidation_count"] = len(tasks)
    report["matrices"] = {}
    for subset in (("all", "novel", "seen") if config["has_composition"] else ("all",)):
        name = MATRIX_NAMES[subset]
        matrix = load_json(snap / name)
        metrics = matrix_metrics(matrix, tasks, exclude_first=subset != "all")
        count = sum(len(row) for row in matrix.values())
        expected_count = len(tasks)*(len(tasks)+(1 if subset == "all" else -1))//2
        require(count == expected_count, f"Unexpected {subset} matrix score count")
        report["matrices"][subset] = {"path": f"snap/{name}", "sha256": sha256(snap / name),
                                      "score_count": count, "metrics": metrics,
                                      "final_stage_scores": matrix[tasks[-1]]}
    if not config["has_composition"]:
        require(all(not (snap / MATRIX_NAMES[subset]).exists() for subset in ("novel", "seen")),
                "Standard protocol unexpectedly wrote composition matrices")
    report["final_stage_scores"] = report["matrices"]["all"]["final_stage_scores"]
    report["matrix_score_count"] = report["matrices"]["all"]["score_count"]
    report["cuda_memory"] = {"max_allocated_bytes": torch.cuda.max_memory_allocated(0),
                              "max_reserved_bytes": torch.cuda.max_memory_reserved(0)}
    report["status"] = "native_training_completed"


def main(argv=None, *, host=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--variant", choices=("public", "paper"), required=True)
    parser.add_argument("--protocol", choices=("vqav2-standard", "vqav2-composition", "nextqa-standard", "nextqa-composition"), required=True)
    parser.add_argument("--fold")
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="full")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(argv)
    options.readiness = options.readiness.resolve(strict=True)
    # Authentication precedes importing any native module or creating output.
    if host is None:
        require_worker()
        authenticate = authenticate_readiness
    else:
        host.allocation()
        authenticate = host.authenticate
    ready = authenticate(options.readiness, options.variant)
    before_stats = input_stats(ready)
    config = profile_for_experiment(ready, options.protocol, options.fold, options.scope, options.experiment)
    require(not os.path.lexists(options.output), f"Output already exists: {options.output}")
    options.output = options.output.resolve()
    protect_output(options.output, options.readiness, ready, dc1=host is None)
    options.output.mkdir(parents=True, exist_ok=False)
    report = {"kind": KIND, "schema_version": 1, "status": "incomplete", "precision": "bf16",
              "dataset": config["dataset"], "protocol": options.protocol, "fold": options.fold,
              "scope": options.scope, "variant": options.variant, "readiness": str(options.readiness),
              "readiness_sha256": sha256(options.readiness), "script_sha256": sha256(Path(__file__).resolve())}
    exit_code = 1
    with (options.output / "native.log").open("x", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                run(options, report, ready, config, host=host)
                exit_code = 0
            except BaseException as error:
                report["status"] = "contract_or_runtime_error"
                report["error"] = {"type": type(error).__name__, "message": str(error)}
                traceback.print_exc()
            finally:
                try:
                    require(sha256(options.readiness) == report["readiness_sha256"], "Readiness changed during execution")
                    require(authenticate(options.readiness, options.variant) == ready,
                            "Authenticated source/input contract changed during execution")
                    require(input_stats(ready) == before_stats, "Source/input stat snapshot changed during execution")
                    report["input_source_stats"] = before_stats
                    report["source_invariance"] = {"ok": True, "verification": "source inventory, SHA256, stat snapshot, patches, and asset links"}
                    report["input_invariance"] = {"ok": True, "verification": "original control, model SHA256, input SHA256 and stat snapshot; HDF5 size+mtime_ns"}
                    if host is not None:
                        report["source_invariance"]["verification"] = "pinned public source inventory and SHA256, patches, stat snapshot"
                        report["input_invariance"]["verification"] = "pinned model and every input SHA256 including HDF5, stat snapshot"
                except BaseException as error:
                    exit_code = 1
                    report["status"] = "contract_or_runtime_error"
                    report["invariance_error"] = {"type": type(error).__name__, "message": str(error)}
                    traceback.print_exc()
    report["exit_code"] = exit_code
    progress(options.output, "execution_finished", status=report["status"], exit_code=exit_code)
    names = ["native.log", "progress.jsonl", "parsed-args.json", "initialization-proof.json",
             "optimizer-update-proof.json", "amp-step-audit.jsonl", "amp-audit-summary.json", "failed-forward.pt"]
    names.extend(f"snap/{entry['name']}" for entry in report.get("checkpoint_writes", []))
    names.extend(entry["path"] for entry in report.get("matrices", {}).values())
    report["artifacts_sha256"] = {name: sha256(options.output / name) for name in names if (options.output / name).is_file()}
    save_json(options.output / "provenance.json", report)
    print(json.dumps({"status": report["status"], "exit_code": exit_code,
                      "provenance": str(options.output / "provenance.json")}, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
