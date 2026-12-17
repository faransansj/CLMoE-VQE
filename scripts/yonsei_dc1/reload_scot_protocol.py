#!/usr/bin/env python3
"""Observe a completed protocol's native eval-only Test, without changing decoding.

Run under single-rank torchrun in a SLURM GPU allocation. --output must be new;
use RUN-reload for automatic discovery by summarize_scot_protocol_runs.py.
Predictions are saved separately per native loader, retaining native question-ID
 types. Quality flags are descriptive, not alternate metrics or full-run claims.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_scot_predictions import (argument_differences, distribution, json_value,
                                       load_json, require, sha256)
from scot_protocol import authenticate_readiness, configure_nextqa_resources, matrix_metrics, native_flags, selected_ids
from scot_ablation import profile_for_experiment

MATRIX_FILES = {"all": "results_matrix.json", "novel": "results_matrix_comp.json",
                "seen": "results_matrix_noncomp.json"}
MATRIX_ATTRS = {"all": "result_matrix", "novel": "result_matrix_comp",
                "seen": "result_matrix_noncomp"}


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def artifact_path(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, f"Unsafe artifact: {relative}")
    result = root / path
    require(result.resolve(strict=True).is_relative_to(root), f"Artifact escapes run: {relative}")
    return result


def authenticate_run(run, *, authenticate=authenticate_readiness):
    """Shared CPU authentication for reload and summary; never executes a model."""
    run = run.resolve(strict=True)
    provenance = load_json(run / "provenance.json")
    require(provenance["kind"] == "SCoT-protocol-training" and provenance["status"] == "native_training_completed"
            and provenance["exit_code"] == 0, "Authenticated native training did not complete successfully")
    require(provenance["precision"] == "bf16", "Expected approved BF16 training")
    ready_path = Path(provenance["readiness"]).resolve(strict=True)
    require(sha256(ready_path) == provenance["readiness_sha256"], "Readiness changed after training")
    ready = authenticate(ready_path, provenance["variant"])
    contract = profile_for_experiment(ready, provenance["protocol"], provenance["fold"], provenance["scope"],
                                      provenance["profile"].get("experiment", "full"))
    require(contract == provenance["profile"], "Recorded native profile differs from readiness")
    if "experiment" in contract:
        evidence = provenance["ablation"]
        require(evidence["experiment"] == contract["experiment"]
                and evidence["configuration"] == contract["consolidation_control"],
                "Ablation configuration differs from paper experiment")
        require(sha256(Path(evidence["helper_path"])) == evidence["helper_sha256"],
                "Ablation implementation changed after training")
        require(evidence["layer_calls"] == (len(contract["tasks"])-1)*25,
                "Ablation did not cover all 24 T5 blocks and the shared group")
    for key in ("dataset", "protocol", "fold", "scope", "tasks"):
        require(provenance[key] == contract[key], f"Training profile mismatch: {key}")
    source = ready["sources"][provenance["variant"]]
    require(Path(provenance["code"]).resolve(strict=True) == Path(source["code"]).resolve(strict=True),
            "Training source root differs from readiness")
    require(provenance["source_files_sha256"] == source["files_sha256"], "Training source hashes changed")
    require(provenance["training_flags"] == native_flags(contract, run / "snap"), "Training flags changed")
    require(provenance["initialization"]["all_pretrained_tensors_preserved"] is True,
            "Pretrained-preserving proof missing")
    require(provenance["optimizer_update"]["finite_changed_update_observed"] is True,
            "Finite optimizer update proof missing")
    require(provenance["input_invariance"]["ok"] is True and provenance["source_invariance"]["ok"] is True,
            "Training input/source invariance missing")
    artifacts = provenance["artifacts_sha256"]
    required = {"parsed-args.json", "native.log", "amp-step-audit.jsonl", "snap/final_model_tv.pth"}
    subsets = ("all", "novel", "seen") if contract["has_composition"] else ("all",)
    required.update("snap/" + MATRIX_FILES[subset] for subset in subsets)
    require(required <= set(artifacts), "Training artifact hashes are incomplete")
    for relative, expected in artifacts.items():
        require(sha256(artifact_path(run, relative)) == expected, f"Training artifact changed: {relative}")
    require(load_json(run / "parsed-args.json") == provenance["parsed_args"], "Parsed args artifact differs")
    matrices = {}
    for subset in subsets:
        relative = "snap/" + MATRIX_FILES[subset]
        evidence = provenance["matrices"][subset]
        require(evidence["path"] == relative and evidence["sha256"] == artifacts[relative],
                f"Matrix provenance mismatch: {subset}")
        matrix = load_json(run / relative)
        metrics = matrix_metrics(matrix, contract["tasks"], exclude_first=subset != "all")
        require(metrics == evidence["metrics"], f"Matrix metrics changed: {subset}")
        require(sum(map(len, matrix.values())) == evidence["score_count"], f"Matrix count changed: {subset}")
        require(matrix[contract["tasks"][-1]] == evidence["final_stage_scores"], f"Final scores changed: {subset}")
        matrices[subset] = matrix
    return run, provenance, ready, contract, matrices


def native_id(row, dataset):
    return int(row["question_id"]) if dataset == "vqav2" else str(row["video"]) + "_" + str(row["qid"])


def typed_ids_equal(actual, expected):
    return actual == expected and all(type(left) is type(right) for left, right in zip(actual, expected))


def run_reload(options, report, *, host=None):
    authenticate = authenticate_readiness if host is None else host.authenticate
    run, provenance, ready, contract, matrices = authenticate_run(options.run, authenticate=authenticate)
    output = options.output
    code = Path(ready["sources"][provenance["variant"]]["code"]).resolve(strict=True)
    for protected in (run, code, Path(ready["datasets"]), Path(ready["model"])):
        require(not output.is_relative_to(protected.resolve()), "Reload output must be outside immutable inputs")
    if host is None:
        require(os.environ.get("SLURM_JOB_ID"), "SLURM allocation required")
        require(os.environ.get("WORLD_SIZE") == "1" and os.environ.get("RANK") == "0"
                and os.environ.get("LOCAL_RANK") == "0", "Single-rank torchrun required")
        allocation = {"slurm_job_id": os.environ["SLURM_JOB_ID"]}
    else:
        allocation = {"allocation": host.allocation()}
        require(provenance["allocation"] == allocation["allocation"], "Training and reload service allocation differ")
        report.update(allocation)
    final = run / "snap/final_model_tv.pth"
    report.update({key: provenance[key] for key in ("dataset", "protocol", "fold", "scope", "variant", "tasks")})
    report["experiment"] = contract.get("experiment", "full")
    report.update(training_precision="bf16", training_run=str(run),
                  training_provenance_sha256=sha256(run / "provenance.json"),
                  readiness=provenance["readiness"], readiness_sha256=provenance["readiness_sha256"],
                  source_files_sha256=provenance["source_files_sha256"], checkpoint=str(final),
                  checkpoint_sha256=provenance["artifacts_sha256"]["snap/final_model_tv.pth"],
                  original_paper_reproduction=False, full_protocol_claim=False,
                  training_amp_audit=provenance["amp_audit"], selected_question_count=0)
    (output / "final_model_tv.pth").symlink_to(final)
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", WANDB_MODE="offline")
    for name, suffix in (("HF_HOME", "hf"), ("TRANSFORMERS_CACHE", "transformers"),
                         ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"), ("WANDB_DIR", "wandb")):
        os.environ[name] = str(output / "runtime-cache" / suffix)
    os.chdir(code)
    sys.path[:0] = [str(code / contract["code_subdir"]), str(code)]
    import torch
    import transformers
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Require exactly one visible CUDA GPU")
    report["runtime"] = dict(python=platform.python_version(), torch=torch.__version__,
                             transformers=transformers.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0), **allocation)
    require(all(report["runtime"][key] == provenance["runtime"][key]
                for key in ("python", "torch", "transformers")), "Reload runtime differs from native training")
    if contract["dataset"] == "nextqa":
        report["runtime"]["nextqa_packages"] = configure_nextqa_resources(ready)
        require(report["runtime"]["nextqa_packages"] == provenance["runtime"]["nextqa_packages"],
                "Reload scorer/dataframe dependencies differ from training")
    native = importlib.import_module(contract["module"])
    flags = native_flags(contract, output)
    require(flags.count("--now_train") == 1 and "--from_scratch" not in flags, "Invalid native train flags")
    flags.remove("--now_train")
    old_argv = sys.argv
    try:
        sys.argv = [contract["module"], *flags]
        args = native.parse_args()
    finally:
        sys.argv = old_argv
    require(not args.now_train and not args.from_scratch and args.load is None
            and args.checkpoint == "None", "Eval must not train, reinitialize, resume, or load another checkpoint")
    args.gpu = args.rank = 0
    args.world_size = 1
    native.args = args
    report["parsed_args"] = json_value(vars(args))
    differences = argument_differences(provenance["parsed_args"], report["parsed_args"],
                                      {"output", "now_train", "gpu", "rank", "world_size", "local_rank"})
    require(not differences, f"Evaluation arguments differ: {differences}")
    report["evaluation_flags"] = flags
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.distributed.init_process_group(backend="nccl")
    try:
        def prohibited(*unused_args, **unused_kwargs):
            raise RuntimeError("Training, optimization, consolidation and checkpoint saves forbidden during reload")

        native.Trainer.train = prohibited
        native.Trainer.train_step = prohibited
        native.Trainer.create_optimizer_and_scheduler = prohibited
        native.Trainer.consolidate = prohibited
        torch.optim.Optimizer.__init__ = prohibited
        trainer = native.Trainer(args, contract["tasks"], train=False)
        require(list(trainer.task_list) == contract["tasks"], "Native task order changed")
        model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        model.train_step = prohibited
        require(not model.config.classifier, "Native protocol requires generation")
        report["generation_config"] = json_value(model.generation_config.to_dict())
        report["native_inference_policy"] = dict(added_autocast=False, forwarded_decoding_overrides=False,
                                                  extra_generation_calls=0, optimizer_calls=0, training_calls=0)
        report["subsets"] = {subset: {} for subset in matrices}
        report["checkpoint_loads"] = []
        report["generation_calls"] = []
        originals = dict(load=torch.load, save=torch.save, state_load=trainer.model.load_state_dict,
                         predict=trainer.predict, step=model.test_step, generate=model.generate)
        current = {"entry": None, "rows": None, "data": None, "tokens": None, "in_step": False}
        checkpoint = {"state": None, "versions": None}
        score_observers = []
        predictions_dir = output / "predictions"
        predictions_dir.mkdir()

        def versions():
            return {key: (value.data_ptr(), value._version) for key, value in model.state_dict().items()}

        def observed_load(path, *positional, **keywords):
            require(isinstance(path, (str, os.PathLike)) and Path(path).resolve(strict=True) == final,
                    f"Unexpected native checkpoint load: {path}")
            require(not report["checkpoint_loads"], "Final checkpoint loaded more than once")
            state = originals["load"](path, *positional, **keywords)
            require(isinstance(state, dict) and state, "Expected bare nonempty state dictionary")
            checkpoint["state"] = state
            report["checkpoint_loads"].append(dict(requested=str(path), resolved=str(final),
                                                    map_location=keywords.get("map_location"), keys=len(state)))
            return state

        def observed_state_load(state, *positional, **keywords):
            original = checkpoint["state"]
            require(original is not None and not positional and keywords.get("strict") is True,
                    "Require exactly one strict final-checkpoint load")
            # NextQA only adapts the DDP key prefix, preserving every tensor object.
            canonical = lambda mapping: {key.removeprefix("module."): value for key, value in mapping.items()}
            before, after = canonical(original), canonical(state)
            require(len(before) == len(original) == len(after) == len(state) and before.keys() == after.keys()
                    and all(before[key] is after[key] for key in before), "Checkpoint tensors changed before load")
            require(all(torch.is_tensor(value) and (not value.is_floating_point()
                        or torch.isfinite(value).all().item()) for value in state.values()),
                    "Nonfinite or non-tensor checkpoint state")
            result = originals["state_load"](state, **keywords)
            require(not result.missing_keys and not result.unexpected_keys, "Strict checkpoint key mismatch")
            report["checkpoint_loads"][0].update(strict=True, finite_tensor_contract=True,
                                                  missing_keys=[], unexpected_keys=[])
            checkpoint["state"] = None
            checkpoint["versions"] = versions()
            return result

        def observed_generate(*positional, **keywords):
            require(current["in_step"] and current["tokens"] is None, "Extra/out-of-step generation")
            require(not positional and set(keywords) == {"input_ids", "vis_inputs"},
                    "Native decoding arguments changed")
            require(not torch.is_autocast_enabled() and not torch.is_autocast_cpu_enabled(),
                    "Native inference must not use autocast")
            generated = originals["generate"](*positional, **keywords)
            require(torch.is_tensor(generated) and generated.ndim == 2, "Expected generated token matrix")
            current["tokens"] = generated
            report["generation_calls"].append(dict(subset=current["entry"]["subset"],
                task=current["entry"]["task"], group=current["entry"]["group"],
                kwargs=sorted(keywords), batch_size=int(generated.shape[0]), autocast_enabled=False))
            return generated

        def observed_step(batch, **keywords):
            require(current["entry"] is not None and not keywords, "Unexpected test_step invocation/overrides")
            current["tokens"] = None
            current["in_step"] = True
            try:
                result = originals["step"](batch)
            finally:
                current["in_step"] = False
            tokens = current["tokens"]
            require(tokens is not None and result.get("token_ids") is tokens, "Native generation result changed")
            ids, answers = batch["question_ids"], result["pred_ans"]
            require(len(ids) == len(answers) == len(tokens), "Prediction batch length mismatch")
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            special = set(trainer.tokenizer.all_special_ids)
            for qid, answer, sequence in zip(ids, answers, tokens.detach().cpu().tolist()):
                require(type(qid) is (int if contract["dataset"] == "vqav2" else str), "Native question ID type changed")
                require(isinstance(answer, str) and all(isinstance(token, int)
                        and 0 <= token < len(trainer.tokenizer) for token in sequence), "Invalid prediction/tokens")
                content = [token for token in sequence if token not in special]
                repetitive = any(content[i:i + 4] == [content[i]] * 4 for i in range(max(0, len(content) - 3)))
                repetitive |= any(content[i:i + width] * 3 == content[i:i + 3 * width]
                                  for width in (2, 3, 4) for i in range(max(0, len(content) - 3 * width + 1)))
                current["rows"].append(dict(question_id=qid, native_answer=answer, token_ids=sequence,
                    content_token_ids=content, repetitive=repetitive,
                    decoded_with_special_tokens=trainer.tokenizer.decode(sequence, skip_special_tokens=False),
                    first_eos_index=next((i for i, token in enumerate(sequence) if token in eos), None)))
                datum = current["data"][qid]
                current["rows"][-1]["source_question"] = json_value({
                    key: datum[key] for key in ("sent", "question", "img_id", "video", "qid", "type",
                                               "bigCate", "label", "answer") if key in datum})
            current["tokens"] = None
            return result

        def observed_predict(loader, *positional, **keywords):
            require(checkpoint["versions"] is not None and versions() == checkpoint["versions"],
                    "Model state changed between checkpoint load and native subsets")
            matches = [("all", task, None) for task, candidate in trainer.test_loader_dict_all.items()
                       if candidate is loader]
            if contract["has_composition"]:
                matches += [("novel" if group == contract["fold"] else "seen", task, group)
                            for task, groups in trainer.test_loader_dict.items()
                            for group, candidate in groups.items() if candidate is loader]
            require(len(matches) == 1, "Cannot uniquely identify native subset loader")
            subset, task, group = matches[0]
            require(subset == "all" or task != contract["tasks"][0], "Composition must omit first task")
            expected = selected_ids(ready, task, subset, contract["fold"], contract["scope"],
                                    group=group if subset == "seen" else None)
            ids = [native_id(row, contract["dataset"]) for row in loader.dataset.data]
            require(expected and typed_ids_equal(ids, expected) and len(ids) == len(set(ids)),
                    f"Native ordered loader IDs changed: {subset}/{task}/{group}")
            entry = dict(subset=subset, task=task, group=group, selected_question_ids=ids,
                         selected_count=len(ids), checkpoint_sha256=report["checkpoint_sha256"])
            sampler = loader.sampler
            require(isinstance(sampler, (torch.utils.data.DistributedSampler, torch.utils.data.SequentialSampler)),
                    "Unexpected stateful/random native evaluation sampler")
            if isinstance(sampler, torch.utils.data.DistributedSampler):
                require(sampler.num_replicas == 1 and sampler.rank == 0, "Native sampler must have one rank")
            # Native DistributedSampler shuffles even in mode=val. Its local
            # seed/epoch iterator is repeatable and does not consume global RNG.
            indices = list(sampler)
            require(sorted(indices) == list(range(len(ids))), "Native sampler must cover every question exactly once")
            generation_order = [ids[index] for index in indices]
            entry["generation_dataset_indices"] = indices
            entry["native_sampler"] = {"class": type(sampler).__name__,
                                       **{name: getattr(sampler, name) for name in
                                          ("seed", "epoch", "shuffle", "drop_last") if hasattr(sampler, name)}}
            target = report["subsets"][subset].setdefault(task, {"groups": {}}) if subset == "seen" else report["subsets"][subset]
            key = group if subset == "seen" else task
            target = target["groups"] if subset == "seen" else target
            require(key not in target, "Duplicate native loader evaluation")
            target[key] = entry
            rows = []
            current.update(entry=entry, rows=rows, data=dict(zip(ids, loader.dataset.data)))
            evaluator = loader.evaluator
            original_score = evaluator.evaluate_raw

            def observed_score(predictions, *score_args, **score_kwargs):
                require(not score_args, "Unexpected native positional scoring filter")
                unfiltered = score_kwargs.get("is_topk_optimal") is None
                references = None
                if unfiltered and contract["dataset"] == "vqav2":
                    references = {qid: copy.deepcopy(evaluator.dataset.id2datum_gt[qid]["answers"])
                                  for qid in predictions}
                result = original_score(predictions, **score_kwargs)
                if unfiltered:
                    require("native_score" not in entry, "Duplicate native unfiltered scoring")
                    require(math.isfinite(result["overall"]), "Nonfinite native score")
                    entry["native_score"] = json_value(result)
                    per_question = getattr(evaluator, "evalQA", {})
                    for row in rows:
                        qid = row["question_id"]
                        if references is not None:
                            row["reference_annotators_before_native_scoring"] = references[qid]
                            row["reference_annotators_after_native_scoring"] = copy.deepcopy(
                                evaluator.dataset.id2datum_gt[qid]["answers"])
                        if qid in per_question:
                            row["native_per_question_score"] = per_question[qid]
                    entry["distribution"] = distribution(rows)
                    entry["examples"] = rows[:3]
                    relative = f"predictions/{subset}-{task}-{group or 'all'}.json"
                    save_json(output / relative, rows)
                    entry["predictions"] = {"path": relative, "sha256": sha256(output / relative)}
                    entry["positive_native_credit_count"] = sum(row.get("native_per_question_score", 0) > 0 for row in rows) if per_question else None
                    rows.clear()
                return result

            evaluator.evaluate_raw = observed_score
            score_observers.append((evaluator, original_score))
            predictions = originals["predict"](loader, *positional, **keywords)
            generated_ids = [row["question_id"] for row in rows]
            require(typed_ids_equal(generated_ids, generation_order),
                    f"Native generation sampler order changed: {subset}/{task}/{group}")
            require(predictions == {row["question_id"]: row["native_answer"] for row in rows},
                    "Native prediction map differs from observed generation")
            entry["generation_question_order"] = generated_ids
            require(versions() == checkpoint["versions"], "Inference mutated loaded model state")
            current.update(entry=None, rows=None, data=None)
            return predictions

        torch.load, torch.save = observed_load, prohibited
        trainer.model.load_state_dict = observed_state_load
        trainer.predict, model.test_step, model.generate = observed_predict, observed_step, observed_generate
        try:
            trainer.Test()
        finally:
            torch.load, torch.save = originals["load"], originals["save"]
            trainer.model.load_state_dict = originals["state_load"]
            trainer.predict, model.test_step, model.generate = originals["predict"], originals["step"], originals["generate"]
            for evaluator, scorer in score_observers:
                evaluator.evaluate_raw = scorer
        require(len(report["checkpoint_loads"]) == 1 and report["checkpoint_loads"][0].get("strict"),
                "Final checkpoint strict load evidence missing")
        require(versions() == checkpoint["versions"], "Native Test changed loaded checkpoint state")
        report["same_checkpoint_all_subsets"] = True
        report["native_result_matrices"] = {}
        quality = []
        for subset, training_matrix in matrices.items():
            native_matrix = getattr(trainer, MATRIX_ATTRS[subset])
            final_scores = native_matrix[contract["tasks"][-1]]
            expected_scores = training_matrix[contract["tasks"][-1]]
            require(set(final_scores) == set(expected_scores) == set(report["subsets"][subset]),
                    f"Incomplete native final row: {subset}")
            report["native_result_matrices"][subset] = native_matrix
            for task, expected_score in expected_scores.items():
                entry = report["subsets"][subset][task]
                groups = entry["groups"] if subset == "seen" else {entry["group"]: entry}
                if subset == "seen":
                    require(list(groups) == [group for group in ready["groups"] if group != contract["fold"]],
                            "Native seen-group order changed")
                    ids = [qid for item in groups.values() for qid in item["selected_question_ids"]]
                    require(typed_ids_equal(ids, selected_ids(ready, task, subset, contract["fold"], contract["scope"])),
                            "Native seen concatenated selection changed")
                    total = sum(item["selected_count"] for item in groups.values())
                    actual = round(sum(item["native_score"]["overall"] * item["selected_count"]
                                       for item in groups.values()) / total, 2)
                    entry.update(selected_question_ids=ids, selected_count=total,
                                 native_score={"overall": actual}, aggregation="round(sum(native_group_overall * group_count) / sum(group_count), 2)")
                else:
                    actual = entry["native_score"]["overall"]
                require(actual == final_scores[task], f"Native scorer/matrix mismatch: {subset}/{task}")
                entry.update(expected_final_stage_score=expected_score, score_agreement=actual == expected_score)
                for group, item in groups.items():
                    dist = item["distribution"]
                    flags = [key for key in ("empty_count", "special_only_count", "repetitive_count") if dist[key]]
                    if dist["unique_answers"] == 1:
                        flags.append("single_answer_collapse")
                    if item["native_score"]["overall"] == 0:
                        flags.append("zero_native_score")
                    if flags:
                        quality.append(dict(subset=subset, task=task, group=group, flags=flags))
                report["selected_question_count"] += entry["selected_count"]
        report["reload_score_agreement"] = all(entry["score_agreement"] for tasks in report["subsets"].values() for entry in tasks.values())
        report["prediction_usefulness"] = dict(flags=quality, status="flagged" if quality else "no_detected_flags",
                                                original_paper_reproduction=False)
        report["scoring_contract"] = "Native evaluate_raw; seen retains native per-group rounded scores weighted by group dataset size. No pooled replacement scorer."
        authenticate(Path(provenance["readiness"]), provenance["variant"])
        require(sha256(final) == report["checkpoint_sha256"]
                and sha256(run / "provenance.json") == report["training_provenance_sha256"], "Training inputs changed during reload")
        report["input_invariance"] = True
        report["status"] = "native_reload_completed" if report["reload_score_agreement"] else "reload_score_mismatch"
        return 0 if report["reload_score_agreement"] else 2
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv=None, *, host=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(argv)
    options.run = options.run.resolve(strict=True)
    options.output = options.output.resolve()
    provenance = load_json(options.run / "provenance.json")
    readiness_path = Path(provenance["readiness"]).resolve(strict=True)
    from run_scot_protocol import protect_output
    paths = load_json(readiness_path) if host is None else host.paths(readiness_path, provenance["variant"])
    protect_output(options.output, readiness_path, paths, dc1=host is None)
    require(not options.output.is_relative_to(options.run) and not options.run.is_relative_to(options.output),
            "Reload output overlaps the immutable training run")
    options.output.mkdir(parents=True, exist_ok=False)
    report = dict(kind="SCoT-protocol-reload", schema_version=1, status="started", reload_score_agreement=False)
    with (options.output / "native.log").open("x", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                exit_code = run_reload(options, report, host=host)
            except Exception as error:
                report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
                traceback.print_exc()
                exit_code = 1
    report["artifacts_sha256"] = {str(path.relative_to(options.output)): sha256(path)
                                 for path in sorted(options.output.rglob("*"))
                                 if path.is_file() and "runtime-cache" not in path.relative_to(options.output).parts
                                 and not path.is_symlink()}
    save_json(options.output / "diagnosis.json", report)
    print(json.dumps(dict(status=report["status"], reload_score_agreement=report["reload_score_agreement"],
                          diagnosis=str(options.output / "diagnosis.json"), error=report.get("error"))))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
