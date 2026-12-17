#!/usr/bin/env python3
"""Offline, CPU-only integrity/readiness check of the approved SCoT exports.

Run inside a Slurm allocation, passing the pinned downloader as --validator-helper
and its --validator-sha256. --code-root contains fresh public/ and paper/ trees.
The output must be new and outside all inputs. This never imports native SCoT,
loads a model/checkpoint, invokes the downloader, or establishes GPU/model proof.
The shared selection verifier also checks uncapped original test partitions for
prepare_scot_control_assets.py --scope full; the standalone audit remains smoke.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys


CHECKPOINT_SHA256 = "9b2e8cdb9a787a6b2d63e3ae9fdc727a1c425208acac1000f4897eb5a40764ea"
ASSETS_SHA256 = "2fc08dcfc26df7f6dd316600076efc45c4de042fb1e992815b9116b4b7114231"
SOURCE_PAIR = "/data/midori/runs/scot-dual-amp-smoke-20261102-183711-dflye373"
REVISION = "99ced5253f5453906e364fd4b27669b18dea8ea4"
VARIANTS = ("public", "paper")
MODEL_FILES = {"config.json", "pytorch_model.bin", "special_tokens_map.json",
               "spiece.model", "tokenizer_config.json"}
PROVENANCE_FILES = ("parsed-args.json", "runtime-packages.json", "preflight-model-config.json")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"),
                                     sort_keys=True).encode()).hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError("Unsafe/noncanonical manifest path: " + name)
    return path


def identity(path):
    info = path.stat()
    return (str(path.resolve(strict=True)), info.st_dev, info.st_ino,
            info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class Audit:
    def __init__(self, report):
        self.report = report
        self.snapshots = {}

    def error(self, kind, **details):
        self.report["errors"].append(dict(kind=kind, **details))

    def watch(self, path):
        # Reject symlink files; prepared root/data/model directory links are not
        # changed. The resolved path in the identity also detects retargeting.
        if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("Expected nonsymlink regular file: " + str(path))
        current = identity(path)
        previous = self.snapshots.setdefault(path, current)
        if previous != current:
            raise ValueError("Input changed during verification: " + str(path))
        return current

    def check_file(self, path, expected_sha, expected_bytes=None):
        record = dict(path=str(path), expected_sha256=expected_sha)
        try:
            info = self.watch(path)
            record.update(bytes=info[4], sha256=digest(path))
            record["ok"] = (record["sha256"] == expected_sha and
                            (expected_bytes is None or info[4] == expected_bytes))
            if expected_bytes is not None:
                record["expected_bytes"] = expected_bytes
            if not record["ok"]:
                self.error("file_integrity", **record)
        except (OSError, ValueError) as error:
            record.update(ok=False, error=str(error))
            self.error("file_unreadable", **record)
        return record

    def finish_snapshot(self):
        changed = []
        for path, before in self.snapshots.items():
            try:
                after = identity(path)
                if path.is_symlink() or after != before:
                    changed.append(str(path))
            except OSError:
                changed.append(str(path))
        self.report["snapshot"] = dict(files=len(self.snapshots), unchanged=not changed,
                                       changed=changed,
                                       identity="resolved path/dev/inode/mode/size/mtime_ns/ctime_ns")
        if changed:
            self.error("snapshot_changed", paths=changed)


def bundle_paths(bundle):
    names = set()
    for root, directories, files in os.walk(bundle, followlinks=False):
        for name in directories + files:
            path = Path(root) / name
            if path.is_symlink():
                raise ValueError("Unexpected bundle symlink: " + str(path))
        names.update((Path(root) / name).relative_to(bundle).as_posix() for name in files)
    return names


def verify_export(audit, stage, helper, profile, pin):
    manifest = stage / "export-manifest.json"
    entry = dict(stage=str(stage), manifest=audit.check_file(manifest, pin), files={})
    if not entry["manifest"]["ok"]:
        raise ValueError("Unauthenticated export: " + str(manifest))
    if profile["sha256"] != pin or helper.SOURCE_PAIR != SOURCE_PAIR:
        raise ValueError("Validator profile does not match approved export/source pair")
    items = helper.validate_manifest(manifest, profile)
    names = {item["path"] for item in items}
    actual = bundle_paths(stage / "bundle")
    if actual != names:
        audit.error("bundle_path_set", stage=str(stage), missing=sorted(names - actual),
                    unexpected=sorted(actual - names))
    # Snapshot the complete payload before hashing, including the large HDF5.
    for item in items:
        safe_relative(item["path"])
        try:
            audit.watch(stage / "bundle" / item["path"])
        except (OSError, ValueError) as error:
            audit.error("snapshot_input", path=item["path"], error=str(error))
    for item in items:
        entry["files"][item["path"]] = audit.check_file(
            stage / "bundle" / item["path"], item["sha256"], item["bytes"])
    entry.update(file_count=len(items), total_bytes=sum(item["bytes"] for item in items),
                 source_pair=SOURCE_PAIR)
    return entry, load_json(manifest)


def verify_original_provenance(audit, checkpoint, assets, code_root, exports, tasks):
    result = {}
    parsed = {}
    model_hashes = {name: exports["assets"]["files"]["models/t5-base/" + name]["sha256"]
                    for name in MODEL_FILES}
    for variant in VARIANTS:
        run = load_json(checkpoint / "bundle" / variant / "manifest.json")
        if run["variant"] != variant or run["revision"] != REVISION or run["tasks"] != tasks:
            audit.error("original_run_contract", variant=variant)
        if set(run["model"]["files_sha256"]) != MODEL_FILES:
            audit.error("original_model_path_set", variant=variant)
        model_checks = {name: model_hashes[name] == run["model"]["files_sha256"].get(name)
                        for name in sorted(MODEL_FILES)}
        if not all(model_checks.values()):
            audit.error("original_model_hashes", variant=variant, matches=model_checks)
        provenance = {}
        for name in PROVENANCE_FILES:
            actual = exports["assets"]["files"]["provenance/" + variant + "/" + name]["sha256"]
            expected = run["native_preflight_sha256"][name]
            provenance[name] = dict(sha256=actual, expected_sha256=expected, ok=actual == expected)
            if actual != expected:
                audit.error("original_preflight_hash", variant=variant, name=name)
        source_hashes = run["source_files_sha256"]
        if not source_hashes:
            raise ValueError("Empty original source file hash map: " + variant)
        source_root = code_root / variant
        for name in source_hashes:
            safe_relative(name)
            try:
                audit.watch(source_root / name)
            except (OSError, ValueError) as error:
                audit.error("source_snapshot_input", variant=variant, path=name, error=str(error))
        sources = {name: audit.check_file(source_root / name, expected)
                   for name, expected in source_hashes.items()}
        parsed[variant] = load_json(assets / "bundle/provenance" / variant / "parsed-args.json")
        args = parsed[variant]
        if (args["test"] != "karpathy_test" or args["valid_topk"] != 100
                or args["n_boxes"] != 36 or args["use_vision"] is not True):
            audit.error("native_evaluation_args", variant=variant)
        result[variant] = dict(model_files=model_checks, provenance=provenance,
                               source_root=str(source_root), source_files=sources,
                               source_file_count=len(sources), revision=run["revision"],
                               patch_sha256=run["patch_sha256"])
    return result


def verify_selection(audit, assets, export, tasks, *, scope="smoke"):
    if scope not in ("smoke", "full"):
        raise ValueError("Unknown evaluation scope: " + str(scope))
    data = assets / "bundle/datasets"
    categories = load_json(data / "ImgId_cate_map.json")
    question_map = load_json(data / "QuesId_task_map.json")
    selected = {}
    task_reports = {}
    sources = Counter()
    subset = {}
    match_key = "exported_smoke_prefix_exact" if scope == "full" else "exact_ids_and_order"
    partition_ids = set()
    full_metadata = None
    if scope == "full":
        metadata_rows = load_json(data / "vqa/karpathy_test.json")
        full_metadata = {row["question_id"]: row for row in metadata_rows}
        if len(full_metadata) != len(metadata_rows):
            raise ValueError("Duplicate original test metadata question ID")
        del metadata_rows
    for task in tasks:
        relative = "datasets/vqa/Partition_Q/karpathy_test_" + task + ".json"
        rows = load_json(assets / "bundle" / relative)
        if not isinstance(rows, list) or not rows:
            raise ValueError("Empty/non-list test partition: " + relative)
        if scope == "full":
            for row in rows:
                qid = row["question_id"]
                image = row["img_id"]
                if type(qid) is not int or qid in partition_ids:
                    raise ValueError("Invalid/duplicate test partition question ID: " + str(qid))
                partition_ids.add(qid)
                question_label = question_map.get(str(qid))
                if (categories.get(image) in range(80)
                        and (type(question_label) is not int or not 0 <= question_label < len(tasks))):
                    audit.error("invalid_question_map", task=task, question_id=qid)
                # Native filtering skips absent categories and categories outside
                # the active groups; preserve that selection rather than remap.
                if not re.fullmatch(r"COCO_(train2014|val2014)_[0-9]{12}", image):
                    audit.error("invalid_native_image_id", task=task, question_id=qid, image=image)
                if full_metadata.get(qid) != row:
                    audit.error("test_partition_metadata_mismatch", task=task, question_id=qid)
                text = row.get("sent", row.get("question"))
                label = row.get("label")
                if (not isinstance(text, str) or not isinstance(label, dict)
                        or not all(isinstance(answer, str) and isinstance(score, (int, float))
                                   and math.isfinite(score) and 0 <= score <= 1
                                   and (score == 0 or bool(answer))
                                   for answer, score in label.items())):
                    audit.error("invalid_native_test_row", task=task, question_id=qid)
        eligible = [row for row in rows if categories.get(row["img_id"]) in range(80)]
        selected[task] = eligible if scope == "full" else eligible[:100]
        ids = [row["question_id"] for row in selected[task]]
        expected = export["selected_question_ids"][task]
        # The export's 100-ID list authenticates historical smoke provenance,
        # not the full partition's size. Full files were authenticated above.
        matches = ids[:100] == expected
        task_reports[task] = dict(partition_rows=len(rows), category_eligible=len(eligible),
                                  selected=len(ids), unique_questions=len(set(ids)),
                                  selected_ids_sha256=json_digest(ids),
                                  exported_ids_sha256=json_digest(expected))
        task_reports[task][match_key] = matches
        if (not matches or (scope == "smoke" and len(ids) != 100)
                or not ids or len(set(ids)) != len(ids)):
            audit.error("native_selection_mismatch", task=task, actual_ids=ids, expected_ids=expected)
        subset[task] = dict(
            selected_question_ids=ids, selected_count=len(ids),
            selected_question_ids_sha256=json_digest(ids),
            partition_sha256=audit.report["exports"]["assets"]["files"][relative]["sha256"],
            partition_rows=len(rows), category_eligible=len(eligible),
            excluded_by_native_category_filter=len(rows) - len(eligible),
            missing_category_rows=sum(row["img_id"] not in categories for row in rows))
        for row in selected[task]:
            image = row["img_id"]
            source = "train2014" if "train2014" in image else "val2014" if "val2014" in image else None
            sources[source] += 1
            if str(row["question_id"]) not in question_map:
                audit.error("missing_question_map", task=task, question_id=row["question_id"])
    if scope == "smoke" and dict(sources) != export["feature_source_counts"]:
        audit.error("feature_source_counts", actual=dict(sources), expected=export["feature_source_counts"])
    required = {row["question_id"] for rows in selected.values() for row in rows}
    if full_metadata is None:
        metadata = {row["question_id"]: row for row in load_json(data / "vqa/karpathy_test.json")
                    if row["question_id"] in required}
    else:
        metadata = {qid: full_metadata[qid] for qid in required if qid in full_metadata}
    annotations = {}
    # Mirror native VQADataset's train then val merge, but retain only needed IDs.
    for source in ("train2014", "val2014"):
        payload = load_json(data / "vqa" / ("v2_mscoco_" + source + "_annotations.json"))
        for row in payload["annotations"]:
            qid = row["question_id"]
            if qid not in required:
                continue
            if scope == "full" and qid in annotations:
                audit.error("duplicate_official_annotation", question_id=qid)
            annotations[qid] = row
        del payload
    for task, rows in selected.items():
        for row in rows:
            qid = row["question_id"]
            meta = metadata.get(qid)
            annotation = annotations.get(qid)
            if meta is None:
                audit.error("missing_official_test_metadata", task=task, question_id=qid)
            elif meta["img_id"] != row["img_id"]:
                audit.error("metadata_image_mismatch", task=task, question_id=qid)
            if annotation is None:
                audit.error("missing_official_annotation", task=task, question_id=qid)
            else:
                if annotation["image_id"] != int(row["img_id"].rsplit("_", 1)[1]):
                    audit.error("annotation_image_mismatch", task=task, question_id=qid)
                answers = annotation.get("answers", [])
                if len(answers) != 10 or any(not isinstance(a.get("answer"), str) for a in answers):
                    audit.error("invalid_annotator_answers", task=task, question_id=qid, count=len(answers))
    images = sorted({row["img_id"] for rows in selected.values() for row in rows})
    report_key = "full_selection" if scope == "full" else "selection"
    audit.report[report_key] = dict(
        tasks=task_reports, question_occurrences=sum(map(len, selected.values())),
        unique_questions=len(required), metadata_covered=len(metadata),
        annotations_covered=len(annotations), required_images=len(images),
        required_images_sha256=json_digest(images), feature_source_counts=dict(sources),
        rule=("native category membership 0..79, original full ordered partitions; no topk or new sampling"
              if scope == "full" else
              "native category membership 0..79, then ordered topk=100; no new sampling"))
    audit.report["evaluation_subset"] = subset
    audit.report["evaluation_contract"] = dict(
        scope=scope, test="karpathy_test", task_order=list(tasks),
        epochs=3 if scope == "full" else 1,
        train_topk=-1 if scope == "full" else 160,
        valid_topk=-1 if scope == "full" else 100)
    if any(not item[match_key] for item in task_reports.values()):
        raise ValueError("Refusing feature inspection for a changed evaluation selection")
    return images


def verify_features(audit, assets, images, *, feature_path=None, report_key="features",
                    scope="Only every unique image required by the authenticated 100x10 selection"):
    import h5py
    import numpy as np

    path = feature_path if feature_path is not None else assets / "bundle/datasets/COCO/features/val2014_obj36.h5"
    report = dict(path=str(path), required_images=len(images), checked_images=0,
                  fields_checked=0, nonfinite_values=0, missing=[], invalid=[],
                  fields=["features", "boxes", "img_h", "img_w"],
                  scope=scope)
    audit.report[report_key] = report
    with h5py.File(path, "r") as store:
        for image in images:
            report["checked_images"] += 1
            if image not in store:
                report["missing"].append(dict(image=image, field=None))
                continue
            values = {}
            for field in report["fields"]:
                key = image + "/" + field
                if key not in store:
                    report["missing"].append(dict(image=image, field=field))
                    continue
                try:
                    value = store[key][()]
                    report["fields_checked"] += 1
                    bad = int(np.count_nonzero(~np.isfinite(value)))
                    report["nonfinite_values"] += bad
                    if bad:
                        report["invalid"].append(dict(image=image, field=field, nonfinite_values=bad))
                    else:
                        values[field] = value
                except (OSError, TypeError, ValueError) as error:
                    report["invalid"].append(dict(image=image, field=field, error=str(error)))
            for field, shape in (("features", (36, 2048)), ("boxes", (36, 4)),
                                 ("img_h", ()), ("img_w", ())):
                if field in values and np.shape(values[field]) != shape:
                    report["invalid"].append(dict(image=image, field=field,
                                                   shape=list(np.shape(values[field])), expected_shape=list(shape)))
                    del values[field]
            for field in ("img_h", "img_w"):
                if field in values and values[field] <= 0:
                    report["invalid"].append(dict(image=image, field=field, error="nonpositive image dimension"))
                    del values[field]
            # Native read_direct converts visual features to float32; report
            # conversion overflow even when the stored numeric value is finite.
            if "features" in values:
                with np.errstate(over="ignore", invalid="ignore"):
                    bad = int(np.count_nonzero(~np.isfinite(np.asarray(values["features"], dtype=np.float32))))
                if bad:
                    report["invalid"].append(dict(image=image, field="features_float32", nonfinite_values=bad))
            if all(field in values for field in ("boxes", "img_h", "img_w")):
                boxes = values["boxes"].copy()
                try:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        boxes[:, (0, 2)] /= values["img_w"]
                        boxes[:, (1, 3)] /= values["img_h"]
                    if not (np.isfinite(boxes).all() and (boxes < 1 + 1e-5).all()
                            and (-boxes < 1e-5).all()):
                        report["invalid"].append(dict(image=image, field="normalized_boxes",
                                                       error="native finite/bounds requirement failed"))
                except (TypeError, ValueError) as error:
                    report["invalid"].append(dict(image=image, field="normalized_boxes", error=str(error)))
    if report["missing"] or report["invalid"]:
        audit.error("required_feature_readiness", missing=len(report["missing"]), invalid=len(report["invalid"]))


def run(args, audit):
    helper_path = args.validator_helper
    helper_record = audit.check_file(helper_path, args.validator_sha256)
    audit.report["validator_helper"] = helper_record
    if not helper_record["ok"]:
        raise ValueError("Unauthenticated validator helper")
    # Its main/fetch functions are never invoked. Avoid writing __pycache__ to
    # the transferred helper directory, even if the caller omitted python -B.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("scot_export_validator", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    exports = audit.report["exports"] = {}
    exports["checkpoint"], _ = verify_export(audit, args.checkpoint_stage, helper,
                                             helper.CHECKPOINT_PROFILE, CHECKPOINT_SHA256)
    exports["assets"], asset_export = verify_export(audit, args.assets_stage, helper,
                                                   helper.EVALUATION_PROFILE, ASSETS_SHA256)
    if audit.report["errors"]:
        raise ValueError("Export integrity failed; refusing to interpret unauthenticated payloads")
    audit.report["original_provenance"] = verify_original_provenance(
        audit, args.checkpoint_stage, args.assets_stage, args.code_root, exports, helper.TASKS)
    images = verify_selection(audit, args.assets_stage, asset_export, helper.TASKS)
    verify_features(audit, args.assets_stage, images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-stage", required=True, type=Path)
    parser.add_argument("--assets-stage", required=True, type=Path)
    parser.add_argument("--code-root", required=True, type=Path,
                        help="Directory containing prepared public/ and paper/ source trees")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file outside all inputs")
    parser.add_argument("--validator-helper", required=True, type=Path,
                        help="Offline fetch_scot_dc1_diagnostics.py; only its validator is called")
    parser.add_argument("--validator-sha256", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID", "").strip():
        parser.error("SLURM_JOB_ID is required before any asset/model/source reads")
    if not re.fullmatch(r"[0-9a-f]{64}", args.validator_sha256):
        parser.error("--validator-sha256 must be a lowercase SHA256 digest")
    output = args.output.resolve()
    for root in (args.checkpoint_stage, args.assets_stage, args.code_root):
        if output == root.resolve() or root.resolve() in output.parents:
            parser.error("--output must be outside all input stages/source roots")
    if output == args.validator_helper.resolve():
        parser.error("--output must not replace the validator helper")
    report = dict(kind="SCoT-evaluation-assets-CPU-readiness", slurm_job_id=os.environ["SLURM_JOB_ID"],
                  ok=False, errors=[], source_pair=SOURCE_PAIR,
                  evidence_scope="Integrity and same-input data readiness only; no model, generation, scorer, reload or GPU execution proof",
                  model_executed=False, gpu_executed=False)
    audit = Audit(report)
    # Reserve the output before expensive reads; never overwrite a prior result.
    try:
        stream = args.output.open("x", encoding="utf-8")
    except OSError as error:
        parser.error("Cannot create new output: " + str(error))
    with stream:
        try:
            run(args, audit)
        except Exception as error:
            audit.error("verification_exception", exception=type(error).__name__, message=str(error))
        finally:
            audit.finish_snapshot()
        report["ok"] = not report["errors"]
        report["error_count"] = len(report["errors"])
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    summary = dict(ok=report["ok"], output=str(output), errors=report["error_count"],
                   checkpoint_manifest_sha256=CHECKPOINT_SHA256, assets_manifest_sha256=ASSETS_SHA256,
                   snapshot_unchanged=report["snapshot"]["unchanged"],
                   required_images=report.get("selection", {}).get("required_images"),
                   evidence="CPU integrity/data readiness only; no GPU/model proof")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
