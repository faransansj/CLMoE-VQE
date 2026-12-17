#!/usr/bin/env python3
"""Observe one native SCoT final-checkpoint reload, without training or re-decoding.

Run with torchrun --standalone --nproc_per_node=1 inside an sbatch GPU allocation.
Stage arguments name directories containing export-manifest.json and bundle/.
The code directory must be the exact corrected source from the run manifest,
with datasets/ and models/ linked to the assets bundle by the caller.
--readiness-report must name a successful verify_scot_evaluation_assets.py report
for these exact stage/source paths; it is checked before native initialization.
With --control-run, use a completed pretrained-preserving smoke or full run's real
provenance/checkpoint and scope. --code and --readiness-report are then inferred
from its authenticated workspace; no synthetic original export is constructed.

Native Trainer.Test builds all ten category-filtered loaders (uncapped for full),
loads output/final_model_tv.pth, calls predict/test_step/generate, and scores with
its annotator-based evaluate_raw. Instrumentation observes those calls only.
The native fp16 flag is retained, but no autocast is added to native inference;
num_beams/gen_max_length flags are NOT forwarded where native predict omits them.
Outputs: diagnosis.json, native.log, native results_matrix.json, and a checkpoint
symlink in a NEW output directory. Full predictions/token IDs live in JSON;
console output is bounded. Exit 0 means score agreement and no detected quality
flags, NOT reproduction of paper performance. Exit 2 means reload-score mismatch;
exit 3 means agreement but invalid/degenerate or zero-credit predictions; exit 1
means a contract/runtime error. Artifacts survive failures. No training gate is
opened by this tool. Repetition/collapse flags are descriptive heuristics, not a
replacement metric. Asset HDF5 content integrity is the transfer verifier's job;
this tool checks its exported size and hashes all other exported assets.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import traceback

# The control runner is deployed alongside this observer, including under -I.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    # Native parse_args contains optimizer classes for some optimizers.
    return json.loads(json.dumps(value, default=str, allow_nan=False))


def argument_differences(original, actual, allowed):
    return {key: {"original": original.get(key), "actual": actual.get(key)}
            for key in sorted(set(original) | set(actual))
            if key not in allowed and (key not in original or key not in actual
                                       or original[key] != actual[key])}


def check_export_file(stage, export, relative, *, hash_content=True):
    entries = [item for item in export["files"] if item["path"] == relative]
    require(len(entries) == 1, f"Missing/duplicate export entry: {relative}")
    entry = entries[0]
    path = stage / "bundle" / relative
    require(path.is_file(), f"Missing exported file: {path}")
    require(path.stat().st_size == entry["bytes"], f"Size mismatch: {path}")
    if hash_content:
        require(sha256(path) == entry["sha256"], f"SHA256 mismatch: {path}")
    return path


def evaluation_flags(argv, output):
    require(isinstance(argv, list) and all(isinstance(x, str) for x in argv),
            "native_train_argv must be a string list")
    positions = [i for i in range(len(argv) - 1)
                 if argv[i:i + 2] == ["-m", "vqacl_tv"]]
    require(len(positions) == 1, "Expected one native -m vqacl_tv entrypoint")
    flags = argv[positions[0] + 2:]
    require(flags.count("--output") == 1 and flags.count("--now_train") == 1,
            "Expected original output and now_train flags exactly once")
    result = []
    i = 0
    while i < len(flags):
        flag = flags[i]
        if flag == "--now_train":
            i += 1
        elif flag == "--output":
            require(i + 1 < len(flags), "Missing original output value")
            result.extend([flag, str(output)])
            i += 2
        elif flag in ("--local_rank", "--local-rank"):
            require(i + 1 < len(flags), "Missing original local rank value")
            i += 2
        elif flag.startswith(("--local_rank=", "--local-rank=")):
            i += 1
        else:
            result.append(flag)
            i += 1
    return result


def distribution(records):
    answers = Counter(row["native_answer"] for row in records)
    return {
        "count": len(records),
        "empty_count": sum(not row["native_answer"].strip() for row in records),
        "eos_present_count": sum(row["first_eos_index"] is not None for row in records),
        "immediate_eos_count": sum(row["first_eos_index"] == 1 for row in records),
        "no_eos_count": sum(row["first_eos_index"] is None for row in records),
        "special_only_count": sum(not row["content_token_ids"] for row in records),
        "repetitive_count": sum(row["repetitive"] for row in records),
        "unique_answers": len(answers),
        "answer_distribution": dict(answers.most_common()),
        "raw_token_lengths": dict(Counter(len(row["token_ids"]) for row in records)),
    }


def run(options, report):
    require(os.environ.get("SLURM_JOB_ID"), "Must run inside a SLURM allocation")
    require(os.environ.get("WORLD_SIZE") == "1", "Require torchrun WORLD_SIZE=1")
    require(os.environ.get("RANK") == "0" and os.environ.get("LOCAL_RANK") == "0",
            "Require torchrun RANK=LOCAL_RANK=0")
    require(os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT"),
            "Missing torchrun rendezvous environment")
    require(platform.python_version() == "3.10.21", "Require native Python 3.10.21")
    checkpoints = options.checkpoint_stage.resolve(strict=True)
    assets = options.assets_stage.resolve(strict=True)
    output = options.output
    control = None
    scope = "smoke"
    stage_task = getattr(options, "stage_task", None)
    require(stage_task is None or options.control_run is not None,
            "Stage evaluation requires an authenticated completed control run")
    if options.control_run is not None:
        from run_scot_initialization_control import load_control_run
        inputs, control = load_control_run(options.control_run, checkpoints, assets, options.variant)
        scope = control.get("scope", "smoke")
        report["training_precision"] = control.get("precision", "fp16")
        code = inputs["code"]
        manifest = inputs["manifest"]
        cp_export = inputs["cp_export"]
        asset_export = inputs["asset_export"]
        run_root = options.control_run.resolve(strict=True)
        require(stage_task is None or (scope == "full" and stage_task in manifest["tasks"]),
                "Stage evaluation requires a full run and a native task")
        checkpoint_name = (stage_task + "_ft.pth"
                           if stage_task is not None and stage_task != manifest["tasks"][-1]
                           else "final_model_tv.pth")
        final = run_root / "snap" / checkpoint_name
        require(sha256(final) == control["artifacts_sha256"]["snap/" + checkpoint_name],
                "Selected consolidated stage checkpoint changed")
        matrix_path = run_root / "snap/results_matrix.json"
        provenance = run_root
        readiness_path = inputs["ready_path"]
        native_train_argv = control["native_train_argv"]
        report["control_run"] = {"path": str(run_root), "kind": control["kind"], "scope": scope,
                                  "provenance_sha256": sha256(run_root / "provenance.json"),
                                  "initialization": control["initialization"],
                                  "optimizer_update": control["optimizer_update"]}
        report["readiness_report"] = {"path": str(readiness_path), "sha256": sha256(readiness_path), "ok": True}
        report["manifest_sha256"] = sha256(inputs["manifest_path"])
        size_only = [entry["path"] for entry in asset_export["files"] if entry["path"].endswith(".h5")]
    else:
        code = options.code.resolve(strict=True)
        readiness_path = options.readiness_report.resolve(strict=True)
        readiness = load_json(readiness_path)
        require(readiness.get("kind") == "SCoT-evaluation-assets-CPU-readiness"
                and readiness.get("ok") is True and readiness.get("errors") == [],
                "CPU readiness report did not pass")
        require(readiness.get("snapshot", {}).get("unchanged") is True,
                "CPU readiness report lacks an unchanged input snapshot")
        for name, stage in (("checkpoint", checkpoints), ("assets", assets)):
            evidence = readiness["exports"][name]
            require(Path(evidence["stage"]).resolve(strict=True) == stage,
                    f"Readiness report {name} stage differs from supplied stage")
            require(evidence["manifest"]["sha256"] == sha256(stage / "export-manifest.json"),
                    f"Readiness report {name} export manifest has changed")
        require(Path(readiness["original_provenance"][options.variant]["source_root"]).resolve(strict=True) == code,
                "Readiness report source root differs from supplied code")
        report["readiness_report"] = {"path": str(readiness_path), "sha256": sha256(readiness_path),
                                      "ok": True, "slurm_job_id": readiness["slurm_job_id"]}
        cp_export = load_json(checkpoints / "export-manifest.json")
        asset_export = load_json(assets / "export-manifest.json")
        require(cp_export["source_pair"] == asset_export["source_pair"],
                "Checkpoint and assets exports refer to different source runs")
        require(readiness["source_pair"] == cp_export["source_pair"],
                "Readiness report refers to a different source run")
        manifest_path = check_export_file(checkpoints, cp_export, f"{options.variant}/manifest.json")
        manifest = load_json(manifest_path)
        require(manifest["variant"] == options.variant, "Variant does not match run manifest")
        require(manifest["revision"] == "99ced5253f5453906e364fd4b27669b18dea8ea4",
                "Unexpected native source revision")
        final = check_export_file(checkpoints, cp_export, f"{options.variant}/snap/final_model_tv.pth")
        matrix_path = check_export_file(checkpoints, cp_export, f"{options.variant}/snap/results_matrix.json")
        for relative, expected in manifest["source_files_sha256"].items():
            require(sha256(code / relative) == expected, f"Source SHA256 mismatch: {relative}")
        size_only = []
        for entry in asset_export["files"]:
            relative = entry["path"]
            hash_content = not relative.endswith(".h5")
            check_export_file(assets, asset_export, relative, hash_content=hash_content)
            if not hash_content:
                size_only.append(relative)
        for name in ("datasets", "models/t5-base"):
            require((code / name).resolve(strict=True) == (assets / "bundle" / name).resolve(strict=True),
                    f"Source {name} must resolve to supplied assets bundle")
        provenance = assets / "bundle" / "provenance" / options.variant
        for name in ("parsed-args.json", "runtime-packages.json", "preflight-model-config.json"):
            require(sha256(provenance / name) == manifest["native_preflight_sha256"][name],
                    f"Native provenance SHA256 mismatch: {name}")
        for name, expected in manifest["model"]["files_sha256"].items():
            require(sha256(code / "models" / "t5-base" / name) == expected,
                    f"Backbone SHA256 mismatch: {name}")
        native_train_argv = manifest["native_train_argv"]
        report["manifest_sha256"] = sha256(manifest_path)
    for protected in (code, checkpoints, assets):
        require(not output.is_relative_to(protected), "Output must be outside all input trees")
    matrix = load_json(matrix_path)
    report.update({
        "source_revision": manifest["revision"], "source_pair": cp_export["source_pair"],
        "source_files_verified": len(manifest["source_files_sha256"]),
        "checkpoint": str(final), "checkpoint_sha256": sha256(final),
        "assets_size_only_not_rehashed": size_only, "native_train_argv": native_train_argv,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "scope": scope, "original_paper_reproduction": False,
        "condition": f"pretrained-preserving-{scope}-modified-initialization" if control else "original-smoke",
        "evaluation_stage": stage_task or manifest["tasks"][-1],
        "includes_future_tasks": stage_task is not None and stage_task != manifest["tasks"][-1],
    })
    (output / "final_model_tv.pth").symlink_to(final)
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE",
                 "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM", "WANDB_MODE",
                 "PYTORCH_CUDA_ALLOC_CONF"):
        os.environ[name] = manifest["environment"][name]
    for name, suffix in (("HF_HOME", "hf"), ("TRANSFORMERS_CACHE", "transformers"),
                         ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"),
                         ("WANDB_DIR", "wandb")):
        os.environ[name] = str(output / "runtime-cache" / suffix)
    os.chdir(code)
    sys.path[:0] = [str(code), str(code / "VL-T5" / "src")]
    import torch
    import transformers
    require(torch.__version__ == "2.2.2+cu121", "Require native torch 2.2.2+cu121")
    require(transformers.__version__ == "4.30.2", "Require native transformers 4.30.2")
    require(torch.cuda.is_available(), "SLURM GPU unavailable")
    require(torch.cuda.device_count() == 1, "Require exactly one SLURM-visible GPU")
    report["runtime"] = {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(0)}
    import vqacl_tv as native
    torch.backends.cudnn.benchmark = True
    flags = evaluation_flags(native_train_argv, output)
    old_argv = sys.argv
    try:
        sys.argv = ["vqacl_tv", *flags]
        args = native.parse_args()
    finally:
        sys.argv = old_argv
    require(not args.now_train and args.load is None and args.checkpoint == "None",
            "Evaluation must not resume training or load another checkpoint")
    expected_topk = -1 if scope == "full" else 100
    require(args.distributed and args.multiGPU and args.valid_topk == expected_topk,
            f"Require authenticated distributed single-rank {scope} evaluation contract")
    args.gpu = args.rank = 0
    args.world_size = 1
    native.args = args  # Native Test/test refer to the module-global parsed args.
    report["evaluation_argv"] = flags
    torch.cuda.set_device(args.gpu)
    torch.distributed.init_process_group(backend="nccl")
    try:
        def prohibited(*unused_args, **unused_kwargs):
            raise RuntimeError("Training/optimizer construction forbidden in reload diagnosis")

        native.Trainer.train = prohibited
        native.Trainer.train_step = prohibited
        native.Trainer.create_optimizer_and_scheduler = prohibited
        trainer = native.Trainer(args, native.All_task, train=False)
        report["parsed_args"] = json_value(vars(args))
        original_args = load_json(provenance / "parsed-args.json")
        allowed = {"output", "now_train", "gpu", "rank", "world_size", "local_rank"}
        differences = argument_differences(original_args, report["parsed_args"], allowed)
        require(not differences, f"Native parsed arguments changed: {differences}")
        if control is not None:
            require(args.from_scratch is False, "Control reload must retain pretrained-preserving initialization")
        tasks = list(trainer.task_list)
        require(tasks == manifest["tasks"] and len(tasks) == 10, "Native task order changed")
        selected = ({task: evidence["selected_question_ids"]
                     for task, evidence in inputs["readiness"]["evaluation_subset"].items()}
                    if scope == "full" else asset_export["selected_question_ids"])
        require(set(selected) == set(tasks), "CPU-selected task set changed")
        for task in tasks:
            require(selected[task] and len(selected[task]) == len(set(selected[task])),
                    f"Expected nonempty unique CPU-selected IDs for {task}")
            if scope == "smoke":
                require(len(selected[task]) == 100, f"Expected exactly 100 smoke IDs for {task}")
        selected_total = sum(len(ids) for ids in selected.values())
        if scope == "full":
            require(len({qid for ids in selected.values() for qid in ids}) == selected_total,
                    "Full CPU selection contains cross-task duplicates")
        report["selected_question_count"] = selected_total
        evaluated_stage = stage_task or tasks[-1]
        expected_scores = matrix[evaluated_stage]
        trained_tasks = tasks[:tasks.index(evaluated_stage)+1]
        require(set(expected_scores) == set(trained_tasks), "Original selected stage is incomplete")
        expected_key = "expected_stage_score" if stage_task is not None else "expected_final_stage_score"
        report["score_comparison_tasks"] = trained_tasks
        model = trainer.model.module
        require(not model.config.classifier, "Expected native generation, not classifier")
        report["generation_config"] = json_value(model.generation_config.to_dict())
        report["native_inference_policy"] = {
            "fp16_flag": args.fp16, "added_autocast": False,
            "num_beams_flag": args.num_beams, "gen_max_length_flag": args.gen_max_length,
            "forwarded_decoding_overrides": False, "extra_generation_calls": 0,
        }
        report["tasks"] = {}
        checkpoint_objects = []
        load_events = []
        original_load = torch.load
        original_state_load = trainer.model.load_state_dict
        original_predict = trainer.predict
        original_step = model.test_step
        original_generate = model.generate
        original_loader = native.get_loader_test
        current = {"task": None, "generation": None}
        task_data = {}
        generation_calls = []
        report["generation_calls"] = generation_calls
        report["checkpoint_loads"] = load_events

        def observed_load(path, *positional, **keywords):
            require(isinstance(path, (str, os.PathLike)), "Unexpected non-path checkpoint load")
            actual = Path(path).resolve(strict=True)
            require(actual == final, f"Native Test attempted other checkpoint: {actual}")
            require(not checkpoint_objects, "Native Test loaded checkpoint more than once")
            state = original_load(path, *positional, **keywords)
            require(isinstance(state, dict) and state, "Expected bare nonempty checkpoint state dict")
            checkpoint_objects.append(state)
            load_events.append({"requested": str(path), "resolved": str(actual),
                                "map_location": keywords.get("map_location"), "keys": len(state)})
            return state

        def observed_state_load(state, *positional, **keywords):
            require(len(checkpoint_objects) == 1 and state is checkpoint_objects[0],
                    "Native model load did not use observed supplied final checkpoint")
            require(not positional and keywords.get("strict") is True,
                    "Standalone reload must use strict=True")
            bad = [key for key, value in state.items()
                   if not torch.is_tensor(value) or
                   (value.is_floating_point() and not torch.isfinite(value).all().item())]
            require(not bad, f"Invalid/nonfinite checkpoint tensors: {bad}")
            result = original_state_load(state, **keywords)
            require(not result.missing_keys and not result.unexpected_keys,
                    "Checkpoint contains missing/unexpected keys")
            load_events[0].update({"strict": True, "missing_keys": list(result.missing_keys),
                                   "unexpected_keys": list(result.unexpected_keys),
                                   "finite_tensor_contract": True})
            # Do not keep the CPU checkpoint resident during generation.
            checkpoint_objects[0] = None
            return result

        def observed_loader(*positional, **keywords):
            loader = original_loader(*positional, **keywords)
            task = keywords["task"]
            ids = [int(row["question_id"]) for row in loader.dataset.data]
            require(ids == selected[task], f"Native category/topk selection changed for {task}")
            task_data[task] = {int(row["question_id"]): row for row in loader.dataset.data}
            report["tasks"][task] = {"selected_question_ids": ids, "selected_count": len(ids),
                                      "predictions": [], expected_key: expected_scores.get(task)}
            evaluator = loader.evaluator
            evaluate_raw = evaluator.evaluate_raw

            def observed_score(predictions, *score_args, **score_kwargs):
                # Native uses keyword filters; record only its unfiltered call.
                require(not score_args, "Unexpected positional evaluate_raw filter")
                references = None
                if score_kwargs.get("is_topk_optimal") is None:
                    references = {int(qid): copy.deepcopy(evaluator.dataset.id2datum_gt[int(qid)]["answers"])
                                  for qid in predictions}
                result = evaluate_raw(predictions, **score_kwargs)
                if references is not None:
                    task_report = report["tasks"][task]
                    require("native_score" not in task_report, "Duplicate native unfiltered scoring")
                    task_report["native_score"] = json_value(result)
                    task_report["native_per_question_scores"] = dict(evaluator.evalQA)
                    for row in task_report["predictions"]:
                        qid = row["question_id"]
                        row["reference_annotators_before_native_scoring"] = references[qid]
                        row["reference_annotators_after_native_scoring"] = copy.deepcopy(
                            evaluator.dataset.id2datum_gt[qid]["answers"])
                        row["native_soft_score_percent"] = evaluator.evalQA[qid]
                return result

            evaluator.evaluate_raw = observed_score
            return loader

        def observed_generate(*positional, **keywords):
            require(current["task"] is not None and current["generation"] is None,
                    "Unexpected generation outside native test_step")
            require(not positional and set(keywords) == {"input_ids", "vis_inputs"},
                    "Native generation arguments changed; do not inject decoding flags")
            event = {"task": current["task"], "kwargs": sorted(keywords),
                     "batch_size": int(keywords["input_ids"].shape[0]),
                     "autocast_enabled": torch.is_autocast_enabled(),
                     "parameter_dtype": str(next(model.parameters()).dtype)}
            generated = original_generate(*positional, **keywords)
            require(torch.is_tensor(generated) and generated.ndim == 2,
                    "Expected native 2D generation token tensor")
            current["generation"] = generated
            generation_calls.append(event)
            return generated

        def observed_step(batch, **keywords):
            require(not keywords, "Native predict unexpectedly forwards test_step overrides")
            current["generation"] = None
            result = original_step(batch, **keywords)
            generated = current["generation"]
            require(generated is not None and result.get("token_ids") is generated,
                    "Native test_step tokens are not the observed generation result")
            ids = [int(qid) for qid in batch["question_ids"]]
            answers = result["pred_ans"]
            require(len(ids) == len(answers) == len(generated), "Prediction batch length mismatch")
            task = current["task"]
            data = task_data[task]
            eos = model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            special = set(trainer.tokenizer.all_special_ids)
            for qid, answer, tokens in zip(ids, answers, generated.detach().cpu().tolist()):
                require(isinstance(answer, str), "Native answer is not a string")
                require(all(isinstance(token, int) and 0 <= token < len(trainer.tokenizer)
                            for token in tokens), "Generated invalid token IDs")
                content = [token for token in tokens if token not in special]
                # Four consecutive identical content tokens, or a length>=2
                # phrase repeated at least three times. Descriptive, not a scorer.
                repetitive = any(content[i:i + 4] == [content[i]] * 4
                                 for i in range(max(0, len(content) - 3)))
                repetitive = repetitive or any(
                    content[i:i + width] * 3 == content[i:i + width * 3]
                    for width in (2, 3, 4) for i in range(max(0, len(content) - width * 3 + 1)))
                question = data[qid]["sent"] if "sent" in data[qid] else data[qid]["question"]
                row = {"question_id": qid, "question": question,
                       "image_id": data[qid]["img_id"], "label": data[qid].get("label"),
                       "native_answer": answer, "token_ids": tokens,
                       "decoded_with_special_tokens": trainer.tokenizer.decode(tokens, skip_special_tokens=False),
                       "content_token_ids": content, "repetitive": repetitive,
                       "first_eos_index": next((i for i, token in enumerate(tokens) if token in eos_ids), None)}
                report["tasks"][task]["predictions"].append(row)
            current["generation"] = None
            return result

        def observed_predict(loader, *positional, **keywords):
            matches = [task for task, candidate in trainer.test_loader_dict_all.items() if candidate is loader]
            require(len(matches) == 1, "Cannot identify native prediction loader")
            task = matches[0]
            current["task"] = task
            predictions = original_predict(loader, *positional, **keywords)
            rows = report["tasks"][task]["predictions"]
            qids = [row["question_id"] for row in rows]
            require(len(qids) == len(set(qids)) == len(selected[task]) and set(qids) == set(selected[task]),
                    f"Native generation question coverage changed: {task}")
            require(predictions == {row["question_id"]: row["native_answer"] for row in rows},
                    f"Native predict map differs from observed generation: {task}")
            report["tasks"][task]["generation_question_order"] = qids
            current["task"] = None
            return predictions

        torch.load = observed_load
        trainer.model.load_state_dict = observed_state_load
        trainer.predict = observed_predict
        model.test_step = observed_step
        model.generate = observed_generate
        native.get_loader_test = observed_loader
        try:
            trainer.Test(load=False)
        finally:
            torch.load = original_load
            trainer.model.load_state_dict = original_state_load
            trainer.predict = original_predict
            model.test_step = original_step
            model.generate = original_generate
            native.get_loader_test = original_loader
        require(len(load_events) == 1 and load_events[0].get("strict"), "Final checkpoint was not strictly loaded")
        all_rows = []
        agreement = []
        for task in tasks:
            task_report = report["tasks"][task]
            rows = task_report["predictions"]
            require(len(rows) == len(selected[task]) and "native_score" in task_report,
                    f"Incomplete native result: {task}")
            actual = task_report["native_score"]["overall"]
            expected = expected_scores.get(task)
            require(math.isfinite(actual) and (expected is None or math.isfinite(expected)), "Nonfinite native scores")
            require(trainer.result_matrix[tasks[-1]][task] == actual, "Trainer/scorer score mismatch")
            task_report["score_agreement"] = (round(actual, 2) == round(expected, 2)) if expected is not None else None
            if expected is not None:
                agreement.append(task_report["score_agreement"])
            task_report["distribution"] = distribution(rows)
            by_id = {row["question_id"]: row for row in rows}
            task_report["examples"] = [by_id[qid] for qid in selected[task][:3]]
            all_rows.extend(rows)
        require(len(all_rows) == selected_total, "Native full prediction count differs from CPU selection")
        if scope == "full":
            require(len({row["question_id"] for row in all_rows}) == selected_total,
                    "Native full prediction coverage contains cross-task duplicates")
        report["scoring_contract"] = (
            "Unmodified native evaluate_raw over every selected question in each task; "
            "unequal task counts are retained, with no per-batch or cross-task reweighting.")
        report["distribution"] = distribution(all_rows)
        report["reload_score_agreement"] = all(agreement)
        report["native_result_matrix"] = trainer.result_matrix
        flags = []
        for key in ("empty_count", "special_only_count", "repetitive_count"):
            if report["distribution"][key]:
                flags.append(key)
        if report["distribution"]["unique_answers"] == 1:
            flags.append("single_answer_collapse")
        positive = sum(row["native_soft_score_percent"] > 0 for row in all_rows)
        if positive == 0:
            flags.append("no_native_annotator_credit")
        report["prediction_usefulness"] = {"status": "not_established" if flags else "nonzero_credit_no_detected_flags",
                                             "flags": flags, "questions_with_positive_native_credit": positive,
                                             "original_paper_reproduction": False}
        report["status"] = "reload_score_mismatch" if not all(agreement) else (
            "reload_agrees_predictions_flagged" if flags else "reload_agrees_no_detected_prediction_flags")
        return 2 if not all(agreement) else (3 if flags else 0)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-stage", type=Path, required=True)
    parser.add_argument("--assets-stage", type=Path, required=True)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--control-run", type=Path,
                        help="Completed initialization-control run; use its real checkpoint and provenance")
    parser.add_argument("--stage-task", help="Evaluate this saved consolidated full-run stage on all tasks, including future tasks")
    parser.add_argument("--variant", choices=("public", "paper"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.control_run is None:
        require(options.code is not None and options.readiness_report is not None,
                "Original reload requires --code and --readiness-report")
    else:
        require(options.code is None and options.readiness_report is None,
                "--control-run infers code/readiness; do not override them")
    options.output = options.output.absolute()
    # Refuse existing paths, including broken symlinks. Never touch source outputs.
    require(not os.path.lexists(options.output), f"Output already exists: {options.output}")
    for source in (options.code, options.control_run, options.checkpoint_stage, options.assets_stage):
        if source is None:
            continue
        require(not options.output.resolve().is_relative_to(source.resolve()),
                "Output must be outside all input trees")
    options.output.mkdir(parents=True, exist_ok=False)
    options.output = options.output.resolve()
    report = {"schema_version": 2, "variant": options.variant, "status": "incomplete",
              "script_sha256": sha256(Path(__file__).resolve()),
              "limits": ["One fresh-process consolidated-checkpoint native Test, no initial/LAST generation or retraining.",
                         "CPU-authenticated scope-selected IDs; native loader ordering checked, sampler order recorded.",
                         "Native evaluate_raw annotator soft score retained, including its reference normalization.",
                         "Score equality at native two-decimal precision is not useful-learning evidence.",
                         "Repetition heuristics describe token patterns; they are not a semantic quality metric."]}
    code = 1
    with (options.output / "native.log").open("x", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                code = run(options, report)
            except BaseException as error:
                report["status"] = "contract_or_runtime_error"
                report["error"] = {"type": type(error).__name__, "message": str(error)}
                traceback.print_exc()
    report["exit_code"] = code
    with (options.output / "diagnosis.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"variant": options.variant, "status": report["status"], "exit_code": code,
                      "reload_score_agreement": report.get("reload_score_agreement"),
                      "prediction_usefulness": report.get("prediction_usefulness"),
                      "error": report.get("error"), "diagnosis": str(options.output / "diagnosis.json")},
                     ensure_ascii=False))
    for task, result in report.get("tasks", {}).items():
        stats = result.get("distribution", {})
        print(json.dumps({"task": task, "expected": result.get("expected_stage_score", result.get("expected_final_stage_score")),
                          "actual": result.get("native_score", {}).get("overall"),
                          "agreement": result.get("score_agreement"),
                          "empty": stats.get("empty_count"), "repetitive": stats.get("repetitive_count"),
                          "examples": [{"question_id": row["question_id"], "question": row["question"][:160],
                                        "prediction": row["native_answer"][:160],
                                        "references": [item["answer"][:80] for item in row["reference_annotators_before_native_scoring"]],
                                        "score": row["native_soft_score_percent"]}
                                       for row in result.get("examples", [])]}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
