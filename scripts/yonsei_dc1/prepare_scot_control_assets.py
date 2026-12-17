#!/usr/bin/env python3
"""Prepare a new, authenticated SCoT initialization-control workspace under Slurm.

CPU only: no native source/model imports or CUDA calls. Requires the sibling
verify_scot_evaluation_assets.py and an explicitly SHA-pinned downloader helper.
Every original export is rehashed; prior evaluation readiness is a required
provenance link, not a replacement for integrity checks. The dataset overlay
contains only links to original files; source copies contain exactly the 62
manifest-listed files per variant. No original path is written or chmod'ed.
Use --scope full for uncapped native test selection and a three-epoch runtime
contract; the default smoke scope preserves the original ordered 100/task test.
"""
import argparse
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_scot_evaluation_assets as evaluation


TRAINING_SHA256 = "f8b45944fb4d4c3055ceb29f9cba65ab0d0eaf0a4cfb3bb9f7b5e8c908cdc202"
SOURCE_COUNT = 62


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_clean(audit):
    require(not audit.report["errors"], "Integrity/readiness errors; refusing workspace materialization")


def verify_prior_readiness(args, audit, exports):
    path = args.evaluation_readiness
    audit.watch(path)
    previous = evaluation.load_json(path)
    audit.report["evaluation_readiness"] = dict(path=str(path), sha256=evaluation.digest(path))
    require(previous.get("kind") == "SCoT-evaluation-assets-CPU-readiness"
            and previous.get("ok") is True and previous.get("errors") == []
            and previous.get("error_count") == 0
            and previous.get("snapshot", {}).get("unchanged") is True
            and previous.get("source_pair") == evaluation.SOURCE_PAIR,
            "Prior evaluation readiness is not a successful original-input report")
    for name in ("checkpoint", "assets"):
        actual = exports[name]
        old = previous["exports"][name]
        require(old["stage"] == actual["stage"], "Prior readiness stage mismatch: " + name)
        for key in ("path", "sha256", "expected_sha256", "bytes", "ok"):
            require(old["manifest"][key] == actual["manifest"][key],
                    "Prior readiness manifest link mismatch: " + name + "/" + key)
        require(set(old["files"]) == set(actual["files"]), "Prior readiness file set mismatch: " + name)
        for relative, current in actual["files"].items():
            for key in ("path", "sha256", "expected_sha256", "bytes", "expected_bytes", "ok"):
                require(old["files"][relative][key] == current[key],
                        "Prior readiness file link mismatch: " + relative + "/" + key)
    for variant in evaluation.VARIANTS:
        old = previous["original_provenance"][variant]
        current = audit.report["original_provenance"][variant]
        require(old["source_root"] == current["source_root"]
                and old["source_file_count"] == current["source_file_count"] == SOURCE_COUNT
                and old["revision"] == current["revision"] == evaluation.REVISION
                and old["patch_sha256"] == current["patch_sha256"]
                and old["model_files"] == current["model_files"]
                and old["provenance"] == current["provenance"],
                "Prior readiness source/model/provenance mismatch: " + variant)
        require(old["source_files"] == current["source_files"],
                "Prior readiness source hash/path mismatch: " + variant)
    audit.report["evaluation_readiness"]["links_match"] = True


def image_source(image):
    match = re.fullmatch(r"COCO_(train2014|val2014)_[0-9]{12}", image)
    require(match is not None, "Unsupported native image ID: " + str(image))
    return match.group(1)


def verify_partitions(args, audit, training, tasks):
    data = args.assets_stage / "bundle/datasets"
    training_data = args.training_stage / "bundle/datasets"
    categories = evaluation.load_json(data / "ImgId_cate_map.json")
    question_map = evaluation.load_json(data / "QuesId_task_map.json")
    images = {"train2014": set(), "val2014": set()}
    partitions = audit.report["partitions"] = {}
    splits = audit.report["splits"] = {}
    all_ids = set()
    for split in ("karpathy_train", "karpathy_val"):
        metadata_rows = evaluation.load_json(data / "vqa" / (split + ".json"))
        metadata = {row["question_id"]: row for row in metadata_rows}
        require(len(metadata) == len(metadata_rows), "Duplicate metadata question ID: " + split)
        del metadata_rows
        seen = set()
        for task in tasks:
            relative = "datasets/vqa/Partition_Q/" + split + "_" + task + ".json"
            rows = evaluation.load_json(training_data / "vqa/Partition_Q" / (split + "_" + task + ".json"))
            require(isinstance(rows, list) and bool(rows), "Empty/non-list partition: " + relative)
            expected = training["partitions"][relative]
            counts = Counter()
            question_labels = Counter()
            task_images = set()
            excluded_by_native_category_filter = 0
            for row in rows:
                qid = row["question_id"]
                image = row["img_id"]
                require(type(qid) is int and qid not in seen,
                        "Invalid/duplicate partition question ID: " + str(qid))
                seen.add(qid)
                question_label = question_map.get(str(qid))
                require(type(question_label) is int and 0 <= question_label < len(tasks),
                        "Missing/out-of-range native question label: " + str(qid))
                question_labels[question_label] += 1
                category = categories.get(image)
                meta = metadata.get(qid)
                require(meta is not None and meta == row,
                        "Partition row differs from original split metadata: " + str(qid))
                text = row.get("sent", row.get("question"))
                require(isinstance(text, str), "Missing native question text: " + str(qid))
                label = row.get("label")
                require(isinstance(label, dict)
                        and all(isinstance(answer, str) and isinstance(score, (int, float))
                                and math.isfinite(score) and 0 <= score <= 1
                                and (score == 0 or bool(answer))
                                for answer, score in label.items()),
                        "Invalid native training/validation labels: " + str(qid))
                source = image_source(image)
                counts[source] += 1
                if category not in range(80):
                    excluded_by_native_category_filter += 1
                    continue
                images[source].add(image)
                task_images.add(image)
            require(len(rows) == expected["rows"] and dict(counts) == expected["feature_source_counts"],
                    "Partition export summary mismatch: " + relative)
            partitions[relative] = dict(rows=len(rows), unique_images=len(task_images),
                                        feature_source_counts=dict(counts), metadata_exact=True,
                                        question_label_counts=dict(question_labels),
                                        native_question_labels_valid=True,
                                        excluded_by_native_category_filter=excluded_by_native_category_filter)
            del rows
        # Official task partitions may cover only a subset of Karpathy metadata.
        # Completeness is authenticated against the exported full partition files.
        require(not all_ids.intersection(seen), "Question IDs overlap across train/validation splits")
        all_ids.update(seen)
        splits[split] = dict(metadata_rows=len(metadata), partition_questions=len(seen),
                            metadata_questions_outside_partitions=len(set(metadata) - seen))
        del metadata
    # Always retain the authenticated smoke provenance, even for full runs.
    asset_export = evaluation.load_json(args.assets_stage / "export-manifest.json")
    test_images = evaluation.verify_selection(audit, args.assets_stage, asset_export, tasks)
    if args.scope == "full":
        test_images = evaluation.verify_selection(
            audit, args.assets_stage, asset_export, tasks, scope="full")
    require_clean(audit)
    for image in test_images:
        images[image_source(image)].add(image)
    feature_scope = ("Every unique native-category-eligible image in full train/validation "
                     "partitions, plus " + ("full native test partitions" if args.scope == "full"
                                           else "original test selection"))
    audit.report["feature_scope"] = dict(
        rule=feature_scope,
        required_images={source: len(names) for source, names in images.items()},
        required_images_sha256={source: evaluation.json_digest(sorted(names)) for source, names in images.items()})
    for source, names in images.items():
        stage = args.training_stage if source == "train2014" else args.assets_stage
        evaluation.verify_features(
            audit, stage, sorted(names),
            feature_path=stage / "bundle/datasets/COCO/features" / (source + "_obj36.h5"),
            report_key="features_" + source, scope=feature_scope)


def materialize(args, audit):
    exports = audit.report["exports"]
    overlay = args.workspace / "datasets"
    overlay.mkdir()
    links = {}
    for name, stage in (("assets", args.assets_stage), ("training", args.training_stage)):
        for relative in exports[name]["files"]:
            parts = evaluation.safe_relative(relative).parts
            if parts[0] != "datasets":
                continue
            destination = args.workspace / relative
            require(relative not in links, "Overlapping dataset exports: " + relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            target = stage / "bundle" / relative
            destination.symlink_to(target)
            links[relative] = str(target)
    copies = audit.report["source_copies"] = {}
    model = args.assets_stage / "bundle/models/t5-base"
    for variant in evaluation.VARIANTS:
        original = args.code_root / variant
        destination = args.workspace / "sources" / variant
        destination.mkdir(parents=True)
        records = audit.report["original_provenance"][variant]["source_files"]
        require(len(records) == SOURCE_COUNT, "Expected exactly 62 source files: " + variant)
        copied = {}
        for relative, record in records.items():
            parts = evaluation.safe_relative(relative).parts
            require(parts[0] not in ("datasets", "models"), "Source manifest contains asset tree: " + relative)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Copy manifest files only: never traverse the original datasets or
            # models links, .git directory, caches, checkpoints or other extras.
            with (original / relative).open("rb") as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            actual = evaluation.digest(target)
            require(actual == record["sha256"], "Source copy hash mismatch: " + relative)
            copied[relative] = dict(path=str(target), sha256=actual, ok=True)
        (destination / "datasets").symlink_to(overlay, target_is_directory=True)
        (destination / "models").mkdir()
        (destination / "models/t5-base").symlink_to(model, target_is_directory=True)
        copies[variant] = dict(source_root=str(destination), source_file_count=len(copied), source_files=copied)
    audit.report["dataset_links"] = links
    audit.report["paths"].update(
        datasets=str(overlay), model=str(model),
        sources={variant: str(args.workspace / "sources" / variant) for variant in evaluation.VARIANTS})


def run(args, audit):
    helper_record = audit.check_file(args.validator_helper, args.validator_sha256)
    audit.report["validator_helper"] = helper_record
    require(helper_record["ok"], "Unauthenticated validator helper")
    spec = importlib.util.spec_from_file_location("scot_control_export_validator", args.validator_helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    exports = audit.report["exports"] = {}
    for name, stage, profile, pin in (
        ("checkpoint", args.checkpoint_stage, helper.CHECKPOINT_PROFILE, evaluation.CHECKPOINT_SHA256),
        ("assets", args.assets_stage, helper.EVALUATION_PROFILE, evaluation.ASSETS_SHA256),
        ("training", args.training_stage, helper.TRAINING_PROFILE, TRAINING_SHA256),
    ):
        exports[name], manifest = evaluation.verify_export(audit, stage, helper, profile, pin)
        if name == "training":
            training = manifest
    require_clean(audit)
    require(exports["training"]["file_count"] == 21, "Training export must have exactly 21 files")
    require(training["prerequisite_evaluation_manifest_sha256"] == evaluation.ASSETS_SHA256,
            "Training export references a different evaluation export")
    for variant in evaluation.VARIANTS:
        expected = exports["checkpoint"]["files"][variant + "/manifest.json"]["sha256"]
        require(training["original_run_manifest_sha256"][variant] == expected,
                "Training export original run manifest mismatch: " + variant)
    audit.report["original_provenance"] = evaluation.verify_original_provenance(
        audit, args.checkpoint_stage, args.assets_stage, args.code_root, exports, helper.TASKS)
    require_clean(audit)
    verify_prior_readiness(args, audit, exports)
    verify_partitions(args, audit, training, helper.TASKS)
    require_clean(audit)
    materialize(args, audit)


def tree_snapshot(roots):
    """Watch directory entries/link targets without traversing asset symlinks."""
    result = {}
    for root in roots:
        paths = [root]
        if root.is_dir() and not root.is_symlink():
            for directory, directories, files in os.walk(root, followlinks=False):
                paths.extend(Path(directory) / name for name in directories + files)
        for path in paths:
            info = path.lstat()
            result[str(path)] = [info.st_dev, info.st_ino, info.st_mode, info.st_size,
                                 info.st_mtime_ns, info.st_ctime_ns,
                                 os.readlink(path) if path.is_symlink() else None]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint-stage", "assets-stage", "training-stage", "code-root",
                   "evaluation-readiness", "validator-helper", "workspace"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--validator-sha256", required=True)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke",
                        help="Full uses uncapped native test partitions; smoke keeps original 100/task")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID", "").strip():
        parser.error("SLURM_JOB_ID is required before asset/model/source reads")
    if not re.fullmatch(r"[0-9a-f]{64}", args.validator_sha256):
        parser.error("--validator-sha256 must be a lowercase SHA256 digest")
    # Resolve once so report paths, overlay links, and runtime bindings agree.
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.absolute())
    if args.workspace.is_symlink():
        parser.error("--workspace must be a new nonsymlink directory")
    args.workspace = args.workspace.resolve()
    roots = [args.checkpoint_stage, args.assets_stage, args.training_stage, args.code_root]
    inputs = roots + [args.evaluation_readiness, args.validator_helper, Path(__file__), Path(evaluation.__file__)]
    for path in inputs:
        resolved = path.resolve()
        if (resolved == args.workspace or resolved in args.workspace.parents
                or args.workspace in resolved.parents):
            parser.error("Workspace must be disjoint from every input path")
    try:
        args.workspace.mkdir(exist_ok=False)
    except OSError as error:
        parser.error("Cannot reserve exclusive new workspace: " + str(error))
    report = dict(kind="SCoT-control-assets-CPU-readiness", scope=args.scope, ok=False, errors=[],
                  slurm_job_id=os.environ["SLURM_JOB_ID"], source_pair=evaluation.SOURCE_PAIR,
                  model_executed=False, gpu_executed=False,
                  evidence_scope="CPU export/data/source integrity only; not training, model quality or GPU proof",
                  paths={key: str(value) for key, value in vars(args).items() if isinstance(value, Path)})
    audit = evaluation.Audit(report)
    snapshots = None
    report_path = args.workspace / "readiness.json"
    with report_path.open("x", encoding="utf-8") as stream:
        # Persist a clearly unsuccessful record even if the batch is interrupted.
        json.dump(dict(report, status="in_progress"), stream, indent=2)
        stream.write("\n")
        stream.flush()
        try:
            snapshots = tree_snapshot(inputs)
            report["input_stat_snapshot"] = snapshots
            run(args, audit)
        except Exception as error:
            audit.error("preparation_exception", exception=type(error).__name__, message=str(error))
        finally:
            audit.finish_snapshot()
            if snapshots is not None:
                try:
                    after = tree_snapshot(inputs)
                    changed = sorted(path for path in set(snapshots) | set(after)
                                     if snapshots.get(path) != after.get(path))
                    report["input_tree_snapshot"] = dict(entries=len(snapshots), unchanged=not changed, changed=changed)
                    if changed:
                        audit.error("input_tree_changed", paths=changed)
                except Exception as error:
                    audit.error("input_tree_snapshot_exception", message=str(error))
            report["ok"] = not report["errors"]
            report["error_count"] = len(report["errors"])
            report["status"] = "complete" if report["ok"] else "failed"
            stream.seek(0)
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.truncate()
    print(json.dumps(dict(ok=report["ok"], scope=args.scope, readiness=str(report_path),
                          errors=report["error_count"],
                          evidence="CPU integrity/data readiness only; no GPU/model execution")), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
