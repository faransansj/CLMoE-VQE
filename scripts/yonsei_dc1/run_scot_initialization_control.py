#!/usr/bin/env python3
"""Run pretrained-preserving SCoT smoke or full standard under single-rank torchrun.

Remove --from_scratch; full scope restores native three epochs and uncapped
train/validation/test. Output and transport local_rank are relocated. Source is never
edited. Native __main__ runs all ten tasks, including replay/consolidation and
native checkpoint/matrix writes. Instrumentation observes initialization and
real AMP/optimizer calls, without changing their arguments or random state.

Use a NEW --output run directory. A successful provenance.json authenticates
this run for diagnose_scot_predictions.py --control-run in a SEPARATE process.
Full scope is a modified-initialization condition, not an original-paper claim.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import runpy
import sys
import traceback

# Keep authenticated sibling deployment usable with Python isolated mode.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_scot_predictions import (
    argument_differences, check_export_file, json_value, load_json, require, sha256,
)

KIND = "SCoT-initialization-only-control"
REVISION = "99ced5253f5453906e364fd4b27669b18dea8ea4"
TRAINING_EXPORT_SHA256 = "f8b45944fb4d4c3055ceb29f9cba65ab0d0eaf0a4cfb3bb9f7b5e8c908cdc202"
ENVIRONMENT = ("HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE",
               "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM", "WANDB_MODE",
               "PYTORCH_CUDA_ALLOC_CONF")
SCOPE_ARGS = {"smoke": {"epochs": 1, "train_topk": 160, "valid_topk": 100},
              "full": {"epochs": 3, "train_topk": -1, "valid_topk": -1}}


def allowed_training_changes(scope):
    require(scope in SCOPE_ARGS, f"Unknown execution scope: {scope}")
    return {"output", "from_scratch", "local_rank"} | (set(SCOPE_ARGS[scope]) if scope == "full" else set())


def progress(output, event, **details):
    """Persist only existing execution boundaries; never schedule extra work."""
    record = {"event": event, "utc": datetime.now(timezone.utc).isoformat(), **details}
    with (output / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def save_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def training_flags(argv, output, scope="smoke"):
    require(isinstance(argv, list) and all(isinstance(x, str) for x in argv),
            "native_train_argv must be a string list")
    positions = [i for i in range(len(argv) - 1) if argv[i:i + 2] == ["-m", "vqacl_tv"]]
    require(len(positions) == 1, "Expected one native -m vqacl_tv entrypoint")
    flags = argv[positions[0] + 2:]
    for flag in ("--output", "--from_scratch", "--now_train", "--fp16"):
        require(flags.count(flag) == 1, f"Expected exactly one original {flag}")
    require(scope in SCOPE_ARGS, f"Unknown execution scope: {scope}")
    for name in SCOPE_ARGS[scope]:
        require(flags.count(f"--{name}") == 1, f"Expected exactly one original --{name}")
    result = []
    i = 0
    while i < len(flags):
        flag = flags[i]
        if flag == "--from_scratch":
            i += 1
        elif flag == "--output":
            require(i + 1 < len(flags), "Missing original output value")
            result.extend([flag, str(output)])
            i += 2
        elif scope == "full" and flag.startswith("--") and flag[2:] in SCOPE_ARGS[scope]:
            require(i + 1 < len(flags), f"Missing original {flag} value")
            result.extend([flag, str(SCOPE_ARGS[scope][flag[2:]])])
            i += 2
        elif flag in ("--local_rank", "--local-rank"):
            require(i + 1 < len(flags), "Missing local rank value")
            i += 2
        elif flag.startswith(("--local_rank=", "--local-rank=")):
            i += 1
        else:
            result.append(flag)
            i += 1
    return result


def require_worker():
    require(os.environ.get("SLURM_JOB_ID"), "Must run inside a SLURM allocation")
    require(os.environ.get("WORLD_SIZE") == "1" and os.environ.get("RANK") == "0"
            and os.environ.get("LOCAL_RANK") == "0", "Require single-rank torchrun")
    require(os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT"),
            "Missing torchrun rendezvous environment")
    require(platform.python_version() == "3.10.21", "Require native Python 3.10.21")


def authenticate_inputs(workspace, checkpoints, assets, variant, scope="smoke"):
    """Authenticate real original exports and the CPU-prepared overlay, not a new export profile."""
    workspace = workspace.resolve(strict=True)
    checkpoints = checkpoints.resolve(strict=True)
    assets = assets.resolve(strict=True)
    ready_path = workspace / "readiness.json"
    ready = load_json(ready_path)
    require(ready.get("ok") is True, "Control workspace readiness did not pass")
    require(scope in SCOPE_ARGS and ready.get("scope", "smoke") == scope,
            "Workspace readiness scope differs from requested execution")
    paths = ready["paths"]
    for name, expected in (("checkpoint_stage", checkpoints), ("assets_stage", assets)):
        require(Path(paths[name]).resolve(strict=True) == expected, f"Readiness {name} differs")
    code = Path(paths["sources"][variant]).resolve(strict=True)
    require(code == workspace / "sources" / variant, "Source must belong to the control workspace")
    datasets = Path(paths["datasets"]).resolve(strict=True)
    require(datasets == workspace / "datasets", "Dataset overlay must belong to workspace")
    model = Path(paths["model"]).resolve(strict=True)
    require(model == (assets / "bundle/models/t5-base").resolve(strict=True), "Model assets changed")
    training = Path(paths["training_stage"]).resolve(strict=True)
    require(sha256(training / "export-manifest.json") == TRAINING_EXPORT_SHA256,
            "Training export manifest differs from approved transfer")
    for name, stage in (("checkpoint", checkpoints), ("assets", assets), ("training", training)):
        evidence = ready["exports"][name]
        require(Path(evidence["stage"]).resolve(strict=True) == stage,
                f"Readiness export stage changed: {name}")
        require(evidence["manifest"]["ok"] is True
                and evidence["manifest"]["sha256"] == sha256(stage / "export-manifest.json"),
                f"Readiness export identity changed: {name}")
    cp_export = load_json(checkpoints / "export-manifest.json")
    asset_export = load_json(assets / "export-manifest.json")
    require(cp_export["source_pair"] == asset_export["source_pair"], "Original source pairs differ")
    manifest_path = check_export_file(checkpoints, cp_export, f"{variant}/manifest.json")
    manifest = load_json(manifest_path)
    require(manifest["revision"] == REVISION and manifest["variant"] == variant,
            "Original run revision/variant differs")
    if scope == "full":
        require(ready.get("kind") == "SCoT-control-assets-CPU-readiness" and ready.get("errors") == [],
                "Full execution requires successful CPU control-asset readiness")
        contract = ready["evaluation_contract"]
        require(contract["scope"] == scope and contract["test"] == "karpathy_test"
                and contract["task_order"] == manifest["tasks"]
                and all(contract[key] == value for key, value in SCOPE_ARGS[scope].items()),
                "Full CPU readiness does not certify native uncapped three-epoch scope")
        selected = ready["evaluation_subset"]
        require(set(selected) == set(manifest["tasks"]), "Full CPU readiness lacks all ten tasks")
        seen = set()
        for task, evidence in selected.items():
            ids = evidence["selected_question_ids"]
            require(ids and all(type(qid) is int for qid in ids)
                    and len(ids) == len(set(ids)) == evidence["selected_count"],
                    f"Full CPU selection is empty, duplicated or inconsistent: {task}")
            require(hashlib.sha256(json.dumps(ids, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
                    == evidence["selected_question_ids_sha256"],
                    f"Full CPU ordered selection digest differs: {task}")
            require(not seen.intersection(ids), f"Full CPU selection overlaps tasks: {task}")
            seen.update(ids)
            partition = datasets / "vqa/Partition_Q" / f"karpathy_test_{task}.json"
            require(sha256(partition) == evidence["partition_sha256"],
                    f"Full test partition changed since CPU readiness: {task}")
    require(len(manifest["source_files_sha256"]) == 62, "Expected exactly 62 original source files")
    for relative, expected in manifest["source_files_sha256"].items():
        require(sha256(code / relative) == expected, f"Source SHA256 mismatch: {relative}")
    actual_source_files = {str(path.relative_to(code)) for path in code.rglob("*") if path.is_file()}
    require(actual_source_files == set(manifest["source_files_sha256"]),
            "Control source tree contains missing/extra files")
    for name, target in (("datasets", datasets), ("models/t5-base", model)):
        require((code / name).is_symlink() and (code / name).resolve(strict=True) == target,
                f"Source {name} link differs")
    for stage, export in ((assets, asset_export), (training, load_json(training / "export-manifest.json"))):
        for entry in export["files"]:
            relative = entry["path"]
            path = check_export_file(stage, export, relative, hash_content=not relative.endswith(".h5"))
            if relative.startswith("datasets/"):
                overlay = datasets / Path(relative).relative_to("datasets")
                require(overlay.resolve(strict=True) == path.resolve(strict=True),
                        f"Overlay does not use immutable input: {relative}")
    provenance = assets / "bundle/provenance" / variant
    for name in ("parsed-args.json", "runtime-packages.json", "preflight-model-config.json"):
        require(sha256(provenance / name) == manifest["native_preflight_sha256"][name],
                f"Original provenance SHA256 mismatch: {name}")
    for name, expected in manifest["model"]["files_sha256"].items():
        require(sha256(model / name) == expected, f"Backbone SHA256 mismatch: {name}")
    return {"workspace": workspace, "code": code, "datasets": datasets, "model": model,
            "ready_path": ready_path, "readiness": ready, "manifest_path": manifest_path, "manifest": manifest,
            "asset_export": asset_export, "cp_export": cp_export, "original_provenance": provenance,
            "checkpoint_stage": checkpoints, "assets_stage": assets, "training_stage": training}


def load_control_run(run, checkpoints, assets, variant):
    """Validate a completed control run before sharing the original reload observer."""
    run = run.resolve(strict=True)
    record = load_json(run / "provenance.json")
    require(record.get("kind") == KIND and record.get("status") == "native_training_completed",
            "Control training did not complete")
    require(record["variant"] == variant and Path(record["run"]).resolve(strict=True) == run,
            "Control provenance run/variant differs")
    scope = record.get("scope", "smoke")
    precision = record.get("precision", "fp16")
    require(precision in ("fp16", "bf16"), "Unknown saved training precision")
    if precision == "bf16":
        observed = record["autocast_observation"]
        require(scope == "full" and observed["dtype"] == "torch.bfloat16"
                and observed["calls"] == record["loss_observation"]["calls"] > 0,
                "BF16 training observation is incomplete")
    inputs = authenticate_inputs(Path(record["workspace"]), checkpoints, assets, variant, scope)
    require(record["readiness_sha256"] == sha256(inputs["ready_path"]), "Readiness changed since training")
    require(record["original_manifest_sha256"] == sha256(inputs["manifest_path"]), "Original manifest changed")
    for relative, expected in record["artifacts_sha256"].items():
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                "Unsafe control artifact path")
        require(sha256(run / relative) == expected, f"Control artifact SHA256 mismatch: {relative}")
    require(record["training_flags"] == training_flags(inputs["manifest"]["native_train_argv"], run / "snap", scope),
            "Control argv contains unapproved changes")
    require(record["native_train_argv"][1:] == ["-m", "vqacl_tv", *record["training_flags"]],
            "Control native argv differs from authenticated training flags")
    original = load_json(inputs["original_provenance"] / "parsed-args.json")
    actual = load_json(run / "parsed-args.json")
    require(not argument_differences(original, actual, allowed_training_changes(scope))
            and actual["from_scratch"] is False
            and all(actual[key] == value for key, value in SCOPE_ARGS[scope].items()),
            "Control parsed arguments contain unapproved scope changes")
    require(record["initialization"]["all_pretrained_tensors_preserved"] is True
            and record["optimizer_update"]["finite_changed_update_observed"] is True,
            "Control initialization/update evidence is incomplete")
    return inputs, record


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(value.numpy()).cast("B")).hexdigest()


def state_digest(state):
    digest = hashlib.sha256()
    tensor_hashes = {}
    for name, value in sorted(state.items()):
        identity = (str(value.device), value.data_ptr(), str(value.dtype), tuple(value.shape), tuple(value.stride()))
        if identity not in tensor_hashes:
            tensor_hashes[identity] = tensor_digest(value)
        digest.update(json.dumps([name, str(value.dtype), list(value.shape), tensor_hashes[identity]],
                                 separators=(",", ":")).encode())
    return digest.hexdigest()


def pretrained_proof(torch, model, model_path):
    """Compare every checkpoint tensor to native initial state, with tied/resized aliases."""
    checkpoint = model_path / "pytorch_model.bin"
    require(checkpoint.is_file(), "Expected original pytorch_model.bin backbone")
    pretrained = torch.load(checkpoint, map_location="cpu")
    state = model.state_dict()
    require(all(not value.is_floating_point() or torch.isfinite(value).all().item()
                for value in state.values()), "Nonfinite native initial model")
    aliases = ("shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight")
    records = []
    ignored = []
    for name, old in pretrained.items():
        if name not in state:
            require(name == "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight",
                    f"Unexpected unmapped pretrained tensor: {name}")
            ignored.append(name)
            continue
        current = state[name].detach().cpu()
        rows = None
        if name in aliases:
            require(old.ndim == current.ndim == 2 and old.shape[1] == current.shape[1],
                    f"Embedding dimensions changed: {name}")
            rows = min(old.shape[0], current.shape[0])
            equal = torch.equal(old[:rows], current[:rows])
        else:
            equal = torch.equal(old, current)
        require(equal, f"Pretrained tensor not preserved: {name}")
        records.append({"name": name, "pretrained_shape": list(old.shape),
                        "native_shape": list(current.shape), "compared_prefix_rows": rows,
                        "equal": equal})
    require(records and "shared.weight" in pretrained, "Backbone state is empty or lacks shared embedding")
    shared = state["shared.weight"]
    alias_report = []
    visual_alias = "encoder.visual_embedding.obj_order_embedding.weight"
    if visual_alias in state:
        aliases = (*aliases, visual_alias)
    for name in aliases:
        value = state[name]
        require(value.data_ptr() == shared.data_ptr() and value.shape == shared.shape,
                f"Native tied embedding alias changed: {name}")
        old = pretrained["shared.weight"]
        rows = min(old.shape[0], value.shape[0])
        require(torch.equal(old[:rows], value[:rows].detach().cpu()), f"Alias prefix changed: {name}")
        alias_report.append({"name": name, "shared_storage": True, "preserved_prefix_rows": rows})
    return {"all_pretrained_tensors_preserved": True, "backbone_sha256": sha256(checkpoint),
            "tensors": records, "ignored_native_unexpected_keys": ignored, "embedding_aliases": alias_report,
            "model_state_sha256_before_training": state_digest(state),
            "new_visual_and_extra_vocabulary_parameters": "native initialization unchanged; not pretrained tensors"}


def load_amp_observer():
    here = Path(__file__).resolve().parent
    candidates = (here / "scot_amp_audit.py", here.parent / "sclab3/scot_amp_audit.py")
    path = next((item for item in candidates if item.is_file()), None)
    require(path is not None, "Deploy scot_amp_audit.py beside this runner")
    spec = importlib.util.spec_from_file_location("scot_amp_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def run(options, report):
    require_worker()
    inputs = authenticate_inputs(options.workspace, options.checkpoint_stage, options.assets_stage,
                                 options.variant, options.scope)
    manifest = inputs["manifest"]
    output = options.output
    for protected in (inputs["workspace"], inputs["checkpoint_stage"], inputs["assets_stage"],
                      inputs["training_stage"]):
        require(not output.is_relative_to(protected), "Output must be outside all immutable inputs")
    snap = output / "snap"
    snap.mkdir()
    flags = training_flags(manifest["native_train_argv"], snap, options.scope)
    report.update({"run": str(output), "workspace": str(inputs["workspace"]),
                   "code": str(inputs["code"]), "original_manifest_sha256": sha256(inputs["manifest_path"]),
                   "readiness_sha256": sha256(inputs["ready_path"]), "source_revision": REVISION,
                   "source_files_sha256": manifest["source_files_sha256"],
                   "original_native_train_argv": manifest["native_train_argv"], "training_flags": flags,
                   "native_train_argv": [sys.executable, "-m", "vqacl_tv", *flags],
                   "slurm_job_id": os.environ["SLURM_JOB_ID"], "scope": options.scope,
                   "condition": f"pretrained-preserving-{options.scope}-{options.precision}-modified-initialization",
                   "full_standard_training": options.scope == "full",
                   "original_paper_reproduction": False})
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ENVIRONMENT:
        os.environ[name] = manifest["environment"][name]
    for name, suffix in (("HF_HOME", "hf"), ("TRANSFORMERS_CACHE", "transformers"),
                         ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"), ("WANDB_DIR", "wandb")):
        os.environ[name] = str(output / "runtime-cache" / suffix)
    os.chdir(inputs["code"])
    sys.path[:0] = [str(inputs["code"]), str(inputs["code"] / "VL-T5/src")]
    import torch
    import transformers
    require(torch.__version__ == "2.2.2+cu121" and transformers.__version__ == "4.30.2",
            "Require native torch/transformers versions")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Require one SLURM-visible GPU")
    report["runtime"] = {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}
    require(options.precision != "bf16" or
            (options.scope == "full" and torch.cuda.is_bf16_supported()),
            "BF16 requires approved full scope and supported hardware")
    expected_dtype = torch.bfloat16 if options.precision == "bf16" else torch.float16
    report["precision"] = options.precision
    report["autocast_observation"] = {"dtype": str(expected_dtype), "calls": 0}
    report["precision_policy"] = {"native_fp16_flag": "legacy AMP enable gate",
                                  "persistent_grad_scaler": "unchanged",
                                  "inference_autocast": "unchanged native behavior"}
    original_autocast = torch.cuda.amp.autocast

    def bf16_autocast(*args, **kwargs):
        require(not args and kwargs.get("dtype", expected_dtype) == expected_dtype,
                "Unexpected native autocast override")
        return original_autocast(**{**kwargs, "dtype": expected_dtype})

    import param
    from trainer_base import TrainerBase
    from Question_type import All_task
    require(list(All_task) == manifest["tasks"] and len(All_task) == 10, "Native ten-task stream changed")
    tasks = list(All_task)
    report["tasks"] = tasks
    original_parse = param.parse_args
    original_create = TrainerBase.create_model
    original_save = torch.save
    original_dump = json.dump
    completed_stages = set()
    original_args = load_json(inputs["original_provenance"] / "parsed-args.json")
    captured = {}
    losses = {"calls": 0, "finite": True}
    update = {"actual_optimizer_calls": 0, "finite_changed_update_observed": False}
    report["loss_observation"] = losses
    report["optimizer_update"] = update

    def parse_args(*positional, **keywords):
        args = original_parse(*positional, **keywords)
        actual = json_value(vars(args))
        # Original preflight records after TrainerBase sets gpu/tokenizer.
        # Compare that same view without mutating native args or consuming RNG.
        actual["gpu"] = 0
        if actual["tokenizer"] is None:
            actual["tokenizer"] = actual["backbone"]
        report["parsed_args_comparison_boundary"] = "original CPU-preflight gpu/tokenizer view"
        differences = argument_differences(original_args, actual, allowed_training_changes(options.scope))
        require(not differences, f"Unapproved parsed argument changes: {differences}")
        require(original_args["from_scratch"] is True and args.from_scratch is False,
                "Expected exactly the approved from_scratch true-to-false change")
        fixed = {**SCOPE_ARGS[options.scope], "seed": 66666,
                 "batch_size": 80, "m_size": 5000, "fp16": True, "memory": True,
                 "now_train": True, "distributed": True, "multiGPU": True}
        require(all(actual.get(key) == value for key, value in fixed.items()), "Native execution contract changed")
        require(args.load is None and args.checkpoint == "None", "Control must not resume another checkpoint")
        report["parsed_args_diff"] = argument_differences(original_args, actual, set())
        save_json(output / "parsed-args.json", actual)
        progress(output, "parsed_args_authenticated", scope=options.scope, **fixed)
        return args

    def create_model(trainer, *positional, **keywords):
        require("model" not in captured, "Unexpected second native model construction")
        actual = json_value(vars(trainer.args))
        for key in ("rank", "world_size", "run_name"):
            actual.pop(key, None)  # Native __main__/main_worker transport bookkeeping.
        differences = argument_differences(original_args, actual, allowed_training_changes(options.scope))
        require(not differences, f"Native Trainer argument changes: {differences}")
        model = original_create(trainer, *positional, **keywords)
        captured["model"] = model
        original_step = model.train_step

        def cpu_snapshot(value):
            if torch.is_tensor(value):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {key: cpu_snapshot(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(cpu_snapshot(item) for item in value)
            return value

        def train_step(*args, **kwargs):
            require(torch.is_autocast_enabled()
                    and torch.get_autocast_gpu_dtype() == expected_dtype,
                    "Native training autocast dtype differs from approved precision")
            report["autocast_observation"]["calls"] += 1
            if report["autocast_observation"]["calls"] == 1:
                progress(output, "training_precision_observed", precision=options.precision,
                         dtype=str(torch.get_autocast_gpu_dtype()))
            rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
            result = original_step(*args, **kwargs)
            for key, value in result.items():
                if key.startswith("loss") and torch.is_tensor(value):
                    losses["finite"] = bool(torch.isfinite(value).all().item())
                    if not losses["finite"]:
                        path = output / "nonfinite-forward.pt"
                        original_save({
                            "model": cpu_snapshot(model.state_dict()),
                            "config": model.config.to_dict(), "training": model.training,
                            "args": cpu_snapshot(args), "kwargs": cpu_snapshot(kwargs),
                            "rng_before_forward": rng,
                            "autocast_enabled": torch.is_autocast_enabled(),
                            "autocast_dtype": str(torch.get_autocast_gpu_dtype()),
                            "completed_finite_calls": losses["calls"],
                            "loss_key": key, "loss": cpu_snapshot(value),
                        }, path)
                        report["nonfinite_forward"] = {"path": str(path), "sha256": sha256(path),
                            "boundary": "post-forward, before backward or optimizer update"}
                    require(losses["finite"], f"Nonfinite native {key}")
            losses["calls"] += 1
            return result

        model.train_step = train_step
        return model

    def save(state, path, *positional, **keywords):
        if isinstance(path, (str, os.PathLike)) and Path(path).resolve() == snap / "initial_weights.pth":
            require("initialization" not in report and update["actual_optimizer_calls"] == 0,
                    "Initial checkpoint must precede all optimizer calls")
            proof = pretrained_proof(torch, captured["model"], inputs["model"])
            proof["native_initial_checkpoint_state_sha256"] = state_digest(state)
            report["initialization"] = proof
            save_json(output / "initialization-proof.json", proof)
            progress(output, "initialization_proven", all_pretrained_tensors_preserved=True,
                     proof="initialization-proof.json")
        result = original_save(state, path, *positional, **keywords)
        if isinstance(path, (str, os.PathLike)) and Path(path).resolve().parent == snap:
            progress(output, "native_checkpoint_saved", checkpoint=Path(path).name)
        return result

    def dump(value, handle, *positional, **keywords):
        result = original_dump(value, handle, *positional, **keywords)
        name = getattr(handle, "name", None)
        if isinstance(name, (str, os.PathLike)) and Path(name).resolve() == snap / "results_matrix.json":
            for index, task in enumerate(tasks):
                scores = value.get(task, {})
                if task not in completed_stages and set(scores) == set(tasks[:index + 1]):
                    completed_stages.add(task)
                    progress(output, "native_stage_completed", stage=task, stage_index=index, scores=scores)
        return result

    def before_update(optimizer, args, kwargs):
        require("initialization" in report, "Optimizer ran before initialization proof")
        if update["finite_changed_update_observed"]:
            return
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        require(parameters and all(torch.isfinite(p.grad).all().item() for p in parameters),
                "Actual optimizer update has missing/nonfinite gradients")
        captured["before_update_hash"] = state_digest(captured["model"].state_dict())
        update.setdefault("model_sha256_before_first_actual_update", captured["before_update_hash"])

    def after_update(optimizer, args, kwargs):
        update["actual_optimizer_calls"] += 1
        if update["finite_changed_update_observed"]:
            return
        state = captured["model"].state_dict()
        require(all(not value.is_floating_point() or torch.isfinite(value).all().item()
                    for value in state.values()), "Actual optimizer update produced nonfinite model tensors")
        require(all(torch.isfinite(parameter).all().item()
                    for group in optimizer.param_groups for parameter in group["params"]),
                "Actual optimizer update produced nonfinite optimizer parameters")
        after = state_digest(state)
        if after != captured["before_update_hash"]:
            update.update(finite_changed_update_observed=True,
                          optimizer_parameters_finite=True,
                          changed_at_optimizer_call=update["actual_optimizer_calls"],
                          model_sha256_before_changed_update=captured["before_update_hash"],
                          model_sha256_after_changed_update=after)
            save_json(output / "optimizer-update-proof.json", update)
            progress(output, "first_finite_changed_update", optimizer_call=update["actual_optimizer_calls"],
                     proof="optimizer-update-proof.json")

    observer, observer_path = load_amp_observer()
    report["amp_observer_sha256"] = sha256(observer_path)
    audit = observer.install_audit(torch, output / "amp-step-audit.jsonl", max_amp_steps=None)
    from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook
    pre_hook = register_optimizer_step_pre_hook(before_update)
    post_hook = register_optimizer_step_post_hook(after_update)
    param.parse_args = parse_args
    TrainerBase.create_model = create_model
    torch.save = save
    json.dump = dump
    old_argv = sys.argv
    completed = False
    try:
        sys.argv = ["vqacl_tv", *flags]
        if options.precision == "bf16":
            torch.cuda.amp.autocast = bf16_autocast
        with audit:
            runpy.run_module("vqacl_tv", run_name="__main__", alter_sys=True)
        completed = True
    finally:
        sys.argv = old_argv
        torch.cuda.amp.autocast = original_autocast
        param.parse_args = original_parse
        TrainerBase.create_model = original_create
        torch.save = original_save
        json.dump = original_dump
        pre_hook.remove()
        post_hook.remove()
        error = sys.exc_info()[1]
        report["amp_audit"] = audit.summary(
            native_completed=completed, error=f"{type(error).__name__}: {error}" if error else None)
        save_json(output / "amp-audit-summary.json", report["amp_audit"])
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    require(update["finite_changed_update_observed"] and losses["calls"] > 0,
            "No finite actual changed optimizer update observed")
    require(audit.optimizer_steps == update["actual_optimizer_calls"] and audit.scaler_instances == 1,
            "Native persistent AMP/update accounting changed")
    matrix = load_json(snap / "results_matrix.json")
    require(set(matrix) == set(tasks), "Native matrix lacks ten stages")
    for index, task in enumerate(tasks):
        require(set(matrix[task]) == set(tasks[:index + 1]), f"Incomplete native stage {task}")
        require(all(math.isfinite(value) for value in matrix[task].values()), f"Nonfinite stage {task}")
    require(completed_stages == set(tasks), "Native progress lacks completed ten-stage matrix writes")
    expected = ["initial_weights.pth", "final_model_tv.pth", "results_matrix.json"]
    expected += [f"{task}_LAST.pth" for task in tasks]
    expected += [f"{task}_ft.pth" for task in tasks[:-1]]
    for name in expected:
        require((snap / name).is_file(), f"Missing native checkpoint/output: {name}")
    artifacts = [f"snap/{name}" for name in expected] + ["parsed-args.json", "initialization-proof.json",
                 "optimizer-update-proof.json", "amp-step-audit.jsonl", "amp-audit-summary.json", "progress.jsonl"]
    report["artifacts_sha256"] = {name: sha256(output / name) for name in artifacts}
    report["final_stage_scores"] = matrix[tasks[-1]]
    report["matrix_score_count"] = sum(len(row) for row in matrix.values())
    report["native_checkpoint_count"] = len(expected) - 1
    report["cuda_memory"] = {"max_allocated_bytes": torch.cuda.max_memory_allocated(0),
                             "max_reserved_bytes": torch.cuda.max_memory_reserved(0)}
    report["status"] = "native_training_completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--checkpoint-stage", type=Path, required=True)
    parser.add_argument("--assets-stage", type=Path, required=True)
    parser.add_argument("--variant", choices=("public", "paper"), required=True)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output = options.output.absolute()
    require(not os.path.lexists(options.output), f"Output already exists: {options.output}")
    for protected in (options.workspace, options.checkpoint_stage, options.assets_stage):
        require(not options.output.resolve().is_relative_to(protected.resolve()), "Output overlaps input tree")
    options.output.mkdir(parents=True, exist_ok=False)
    options.output = options.output.resolve()
    report = {"kind": KIND, "schema_version": 2, "variant": options.variant, "scope": options.scope,
              "status": "incomplete",
              "script_sha256": sha256(Path(__file__).resolve())}
    code = 1
    with (options.output / "native.log").open("x", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                run(options, report)
                code = 0
            except BaseException as error:
                report["status"] = "contract_or_runtime_error"
                report["error"] = {"type": type(error).__name__, "message": str(error)}
                traceback.print_exc()
    report["exit_code"] = code
    save_json(options.output / "provenance.json", report)
    print(json.dumps({"variant": options.variant, "status": report["status"], "exit_code": code,
                      "error": report.get("error"), "provenance": str(options.output / "provenance.json")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
