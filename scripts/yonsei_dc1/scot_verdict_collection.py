"""Collect finalized SCoT summaries without re-running their native evaluation."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


_METRICS = ("AP", "AF", "BWT")
_AMP_COUNTS = ("attempts", "applied", "skipped", "bf16_context_calls")
_VARIANTS = ("public", "paper")
_COMPARISON_NOTE = (
    "Public minus paper differences are descriptive only; they do not establish "
    "superiority, statistical significance, or original-paper reproduction. "
    "Metrics are unweighted arithmetic means over the manifest's complete folds."
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def _number(value, label):
    _require(type(value) in (int, float) and math.isfinite(value), label + " must be finite numeric data")
    return value


def _metrics(value, subsets, label):
    _require(isinstance(value, dict) and set(value) == set(subsets), label + " subset set differs")
    for subset in subsets:
        entry = value[subset]
        _require(isinstance(entry, dict) and set(entry) == set(_METRICS), label + " metric set differs")
        for metric in _METRICS:
            _number(entry[metric], f"{label}.{subset}.{metric}")


def _counts(value, label):
    _require(isinstance(value, dict), label + " must be an object")
    for key in _AMP_COUNTS:
        _require(type(value.get(key)) is int and value[key] >= 0, f"{label}.{key} must be a nonnegative integer")
    _require(value["attempts"] == value["applied"] + value["skipped"], label + " attempts differ from applied + skipped")
    _require(value["bf16_context_calls"] == value["attempts"], label + " BF16 calls differ from attempts")
    _require(value["applied"] > 0, label + " has no applied optimizer updates")


def _index_runs(runs, label):
    _require(isinstance(runs, list) and runs, label + " must contain runs")
    indexed = {}
    for run in runs:
        _require(isinstance(run, dict), label + " contains a non-object run")
        path = run.get("run")
        _require(isinstance(path, str) and path, label + " has a missing run path")
        _require(path not in indexed, label + " contains duplicate run: " + path)
        indexed[path] = run
    return indexed


def _validate_summary(summary, spec):
    """Check the authenticated summary's identity and arithmetic, not its artifacts."""
    _require(summary.get("kind") == "SCoT-protocol-summary", "Unexpected summary kind")
    _require(type(summary.get("schema_version")) is int and summary["schema_version"] == 1,
             "Unsupported summary schema")
    _require(summary.get("ok") is True and summary.get("errors") == [], "Summary is not an error-free success")
    for key in ("protocol", "experiment"):
        _require(isinstance(spec.get(key), str) and spec[key], "Manifest is missing " + key)
        _require(summary.get(key) == spec[key], "Summary identity differs: " + key)
    _require(summary.get("scope") == "full" and summary.get("smoke_gate") is False
             and summary.get("full_protocol_claim") is True, "Summary is not a full-scope verdict")

    expected = _index_runs(spec.get("runs"), "Manifest")
    actual = _index_runs(summary.get("runs"), "Summary")
    _require(set(actual) == set(expected), "Summary run set differs from manifest")
    composition = spec["protocol"].endswith("-composition")
    subsets = ("all", "novel", "seen") if composition else ("all",)
    folds = {variant: [] for variant in _VARIANTS}
    for path, run in actual.items():
        manifest_run = expected[path]
        variant = run.get("variant")
        _require(isinstance(variant, str) and variant in _VARIANTS, "Unknown run variant: " + path)
        for key in ("variant", "fold"):
            _require(key in run and key in manifest_run and run[key] == manifest_run[key],
                     f"Run {key} differs from manifest: {path}")
        fold = run["fold"]
        _require((isinstance(fold, str) and bool(fold)) if composition else fold is None,
                 "Invalid protocol fold: " + path)
        _require(fold not in folds[variant], "Duplicate variant/fold: " + path)
        folds[variant].append(fold)
        for key in ("protocol", "experiment"):
            _require(run.get(key) == spec[key], f"Run {key} differs from manifest: {path}")
        _require(run.get("scope") == "full", "Run is not full scope: " + path)
        _require(run.get("reload_score_agreement") is True, "Native reload did not agree: " + path)
        for key in ("training_provenance_sha256", "diagnosis_sha256"):
            digest = run.get(key)
            _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None,
                     f"Missing or invalid {key}: {path}")
        _metrics(run.get("metrics"), subsets, "Run metrics: " + path)
        amp = run.get("amp")
        _counts(amp, "Run AMP: " + path)
        _require(amp.get("all_applied_gradients_finite") is True, "Finite applied-gradient proof missing: " + path)
        if "scaler_instances" in amp:
            _require(type(amp["scaler_instances"]) is int and amp["scaler_instances"] == 1,
                     "Persistent scaler count differs: " + path)

    _require(set(folds["public"]) == set(folds["paper"]), "Variants cover different folds")
    _require(all(len(folds[variant]) == (5 if composition else 1) for variant in _VARIANTS),
             "Full summary requires both variants and every protocol fold")
    if composition:
        _require(summary.get("complete_five_folds_per_variant") is True, "Five-fold completion claim missing")

    reported_variants = summary.get("variants")
    _require(isinstance(reported_variants, dict) and set(reported_variants) == set(_VARIANTS),
             "Summary must contain exactly public and paper variants")
    variants = {}
    for variant in _VARIANTS:
        reported = reported_variants[variant]
        _require(isinstance(reported, dict), "Variant summary must be an object")
        runs = [run for run in actual.values() if run["variant"] == variant]
        copied_runs = _index_runs(reported.get("runs"), "Variant " + variant)
        _require(copied_runs == {run["run"]: run for run in runs}, "Variant run copies differ: " + variant)
        reported_folds = reported.get("folds")
        _require(isinstance(reported_folds, list) and len(reported_folds) == len(folds[variant])
                 and all(fold in folds[variant] for fold in reported_folds)
                 and len(set(reported_folds)) == len(reported_folds), "Variant fold list differs: " + variant)
        metrics = reported.get("fold_mean_metrics")
        _metrics(metrics, subsets, variant + " fold mean metrics")
        for subset in subsets:
            for metric in _METRICS:
                mean = sum(run["metrics"][subset][metric] for run in runs) / len(runs)
                _require(math.isfinite(mean) and math.isclose(metrics[subset][metric], mean, rel_tol=1e-12, abs_tol=1e-12),
                         f"Variant mean differs from runs: {variant}.{subset}.{metric}")
        totals = reported.get("amp_totals")
        _counts(totals, variant + " AMP totals")
        _require(all(totals[key] == sum(run["amp"][key] for run in runs) for key in _AMP_COUNTS),
                 "Variant AMP totals differ from runs: " + variant)
        variants[variant] = dict(folds=reported_folds, fold_mean_metrics=metrics,
                                 amp_totals={key: totals[key] for key in _AMP_COUNTS})

    differences = {
        subset: {metric: variants["public"]["fold_mean_metrics"][subset][metric]
                 - variants["paper"]["fold_mean_metrics"][subset][metric] for metric in _METRICS}
        for subset in subsets
    }
    _metrics(differences, subsets, "Public minus paper differences")
    evidence = [dict(run=path, training_provenance_sha256=actual[path]["training_provenance_sha256"],
                     diagnosis_sha256=actual[path]["diagnosis_sha256"], reload_score_agreement=True)
                for path in expected]
    return dict(covered_runs=list(expected), variants=variants, public_minus_paper=differences,
                evidence=evidence, comparison_note=_COMPARISON_NOTE)


def _waiting_status(state):
    if state == "NOT_IN_QUEUE":
        return "awaiting_verdict"
    if state in {"RUNNING", "COMPLETING", "SUSPENDED", "RESIZING", "SIGNALING", "STAGE_OUT"}:
        return "running"
    if state in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"}:
        return "failed"
    return "pending"


def collect_verdicts(verdicts, payloads, output) -> list[dict]:
    """Cache finalized raw JSON and atomically publish manifest-bound analysis.

    ``verdicts`` and ``payloads`` are lists of manifest specs and remote records.
    Only NOT_IN_QUEUE payloads may supply new summaries. Existing cache entries
    are revalidated even with no remote payload; failed/invalid summaries never
    expose metrics or run coverage. This module performs no remote operations.
    """
    output = Path(output)
    payload_by_job = {}
    duplicate_payloads = set()
    for payload in payloads:
        job_id = str(payload["job_id"])
        if job_id in payload_by_job:
            duplicate_payloads.add(job_id)
        payload_by_job[job_id] = payload

    results = []
    for spec in verdicts:
        job_id = str(spec["job_id"])
        payload = payload_by_job.get(job_id, {})
        state = str(payload.get("state", "UNKNOWN")).upper()
        result = dict(job_id=job_id, protocol=spec.get("protocol"), experiment=spec.get("experiment"),
                      path=spec.get("path"), state=state, status=_waiting_status(state),
                      covered_runs=[], summary_sha256=None, errors=[])
        if "replaces" in spec:
            result["replaces"] = spec["replaces"]
        results.append(result)
        try:
            _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", job_id) is not None, "Unsafe job ID for cache filename")
            _require(job_id not in duplicate_payloads, "Multiple remote payloads for job " + job_id)
            cache = output / "collected" / (job_id + ".json")
            raw = None
            if state == "NOT_IN_QUEUE" and payload.get("summary") is not None:
                _require(isinstance(payload["summary"], str), "Remote summary must be raw JSON text")
                raw = payload["summary"].encode("utf-8")
                result["source"] = "remote"
            elif cache.exists():
                raw = cache.read_bytes()
                result["source"] = "cache"
            if raw is None:
                if payload.get("error"):
                    result["errors"].append(str(payload["error"]))
                if result["status"] == "failed":
                    result["errors"].append("Verdict job ended with scheduler state " + state)
                continue
            result["summary_sha256"] = hashlib.sha256(raw).hexdigest()
            try:
                summary = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            except (ValueError, UnicodeError):
                # The observer skips cached jobs; discard unreadable cache entries
                # so a truncated transfer can be fetched again next observation.
                if result["source"] == "cache":
                    cache.unlink(missing_ok=True)
                raise
            if result["source"] == "remote":
                _atomic_write(cache, raw)
            _require(isinstance(summary, dict), "Summary must be a JSON object")
            # Failed jobs can legitimately lack protocol identity and aggregate fields.
            if summary.get("ok") is False:
                result["status"] = "failed"
                errors = summary.get("errors")
                result["errors"] = [str(error) for error in errors] if isinstance(errors, list) and errors else ["Summary reports ok=false"]
                continue
            validated = _validate_summary(summary, spec)
            result.update(validated)
            result["status"] = "passed"
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            result["status"] = "invalid"
            result["errors"].append(f"{type(error).__name__}: {error}")

    baselines = [result for result in results
                 if result["status"] == "passed" and result["experiment"] == "full"]
    for result in results:
        if result["status"] != "passed" or result["experiment"] == "full":
            continue
        comparisons = []
        for baseline in baselines:
            if baseline["protocol"] != result["protocol"]:
                continue
            differences = {
                variant: {
                    subset: {
                        metric: result["variants"][variant]["fold_mean_metrics"][subset][metric]
                        - baseline["variants"][variant]["fold_mean_metrics"][subset][metric]
                        for metric in _METRICS
                    }
                    for subset in result["variants"][variant]["fold_mean_metrics"]
                }
                for variant in _VARIANTS
            }
            if not all(math.isfinite(value) for subsets in differences.values()
                       for metrics in subsets.values() for value in metrics.values()):
                result.setdefault("comparison_errors", []).append(
                    "Nonfinite difference against baseline " + baseline["job_id"])
                continue
            comparisons.append(dict(baseline_job_id=baseline["job_id"],
                                    experiment_minus_full=differences))
        result["baseline_comparisons"] = comparisons

    analysis = dict(kind="SCoT-watchdog-analysis", schema_version=1,
                    generated_at=datetime.now(timezone.utc).isoformat(),
                    comparison_note=_COMPARISON_NOTE, results=results)
    _atomic_write(output / "analysis.json", (json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    return results
