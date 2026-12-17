"""Read SCoT AMP probe/smoke evidence without launching work or changing runs.

Native smoke completion alone never establishes effective learning. Probe exit 0
means only the four-attempt instrumentation boundary, not task or smoke completion.
"""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

BASE_PATH = Path("/home/user/midori/src/tools/scot-smoke-upload-lzk64u/status_scot_smoke.py")
BASE_SHA256 = "f893cc6b44eb09215d84337fd8a3e664f1e4d4848c07550d975764fcacd52f00"


def load_base():
    if not BASE_PATH.is_file() or BASE_PATH.is_symlink():
        raise ValueError("Trusted status helper missing")
    digest = hashlib.sha256(BASE_PATH.read_bytes()).hexdigest()
    if digest != BASE_SHA256:
        raise ValueError("Trusted status helper hash mismatch")
    spec = importlib.util.spec_from_file_location("authenticated_scot_smoke_status", str(BASE_PATH))
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def read_events(path):
    """Keep all four probe events visible and bound full-smoke output, not evidence files."""
    recent = deque(maxlen=8)
    counts = {}
    applied = 0
    finite_applied = 0
    anomalous_applied = deque(maxlen=8)
    error = None
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError("event is not an object")
                    kind = event.get("event", "missing-event-type")
                    counts[kind] = counts.get(kind, 0) + 1
                    recent.append(event)
                    if kind == "amp_attempt" and event.get("optimizer_called") is True:
                        applied += 1
                        norm = event.get("clip_norm")
                        found_inf = event.get("found_inf")
                        if (type(norm) in (int, float) and math.isfinite(norm)
                                and type(found_inf) in (int, float) and found_inf == 0):
                            finite_applied += 1
                        else:
                            anomalous_applied.append(event)
                except (ValueError, TypeError) as exc:
                    error = "line {}: {}; raw={}".format(number, exc, line[:500].rstrip())
                    break
    except (OSError, UnicodeError) as exc:
        error = str(exc)
    return dict(counts=counts, recent=list(recent), error=error,
                applied_attempts=applied, finite_applied_attempts=finite_applied,
                anomalous_applied_attempts=applied - finite_applied,
                anomalous_applied_recent=list(anomalous_applied))


def audit_status(base, run, probe_only, exit_code):
    summary = None
    error = None
    try:
        summary = base.read_json(run / "amp-audit-summary.json")
        if not isinstance(summary, dict):
            raise ValueError("summary is not an object")
    except (OSError, ValueError) as exc:
        error = str(exc)
    print("AMP_AUDIT_SUMMARY:", json.dumps(summary, sort_keys=True))
    if error:
        print("AMP_AUDIT_SUMMARY_UNAVAILABLE:", base.bounded(error))
    events = read_events(run / "amp-step-audit.jsonl")
    print("AMP_EVENT_COUNTS:", json.dumps(events["counts"], sort_keys=True))
    print("APPLIED_GRADIENT_EVIDENCE:", json.dumps({key: events[key] for key in
        ("applied_attempts", "finite_applied_attempts", "anomalous_applied_attempts")}, sort_keys=True))
    for event in events["anomalous_applied_recent"]:
        print("ANOMALOUS_APPLIED_GRADIENT:", json.dumps(event, sort_keys=True))
    if events["error"]:
        print("AMP_EVENTS_INCOMPLETE_OR_UNREADABLE:", base.bounded(events["error"]))
    print("AMP_EVENTS_RECENT: last 8 parsed events; complete evidence remains in amp-step-audit.jsonl")
    for event in events["recent"]:
        print(json.dumps(event, sort_keys=True))
    counters = ("amp_attempts", "optimizer_steps", "skipped_steps", "scaler_instances", "nonfinite_gradient_attempts")
    valid = (summary is not None and summary.get("kind") == "SCoT-AMP-audit"
             and summary.get("probe_only") is probe_only and summary.get("error") is None
             and all(type(summary.get(key)) is int and summary[key] >= 0 for key in counters)
             and events["error"] is None)
    if valid:
        valid = (summary["amp_attempts"] == events["counts"].get("amp_attempt", 0)
                 and summary["scaler_instances"] == events["counts"].get("scaler_created", 0)
                 and summary["optimizer_steps"] == events["counts"].get("optimizer_step", 0))
    if not valid:
        state = "AUDIT_MISSING_INCOMPLETE_OR_ERROR; no completion or learning gate passed"
        passed = False
    elif probe_only:
        passed = (exit_code == "0" and summary["amp_attempts"] == 4
                  and summary.get("stop_reason") == "max_amp_steps" and summary.get("native_completed") is False)
        state = ("COMPLETED_FOUR_ATTEMPT_PROBE; native task/smoke NOT completed; causal launch gate is separate"
                 if passed else "PROBE_INCOMPLETE; inspect raw exit and audit evidence")
    else:
        passed = (exit_code == "0" and summary.get("native_completed") is True
                  and summary.get("stop_reason") == "native_return" and summary["optimizer_steps"] > 0
                  and events["finite_applied_attempts"] > 0 and events["anomalous_applied_attempts"] == 0)
        if summary["optimizer_steps"] == 0:
            state = "NO_OPTIMIZER_STEP; effective-learning gate FAILED even if native artifacts completed"
        elif events["anomalous_applied_attempts"] > 0:
            state = "ANOMALOUS_APPLIED_GRADIENT; found_inf nonzero or clip norm missing/nonfinite; gate FAILED"
        elif passed:
            state = ("UPDATE_CALLS_OBSERVED with finite clip norms and zero found_inf on every applied attempt; "
                     "saved checkpoint delta/finite tensors, useful scores, and reload agreement remain separate gates")
        else:
            state = "FIXED_SMOKE_AUDIT_INCOMPLETE_OR_NO_FINITE_APPLIED_ATTEMPT; learning not accepted"
    print("AMP_GATE:", state)
    return passed


def probe_status(base, name, entry, pair):
    run = Path(entry["run"])
    if run.resolve() != (pair / name).resolve():
        raise ValueError("Variant run escapes pair: " + name)
    print("\n==", name, "RUN:", run, "LAUNCH_STATE:", entry.get("state"))
    pid = entry.get("pid")
    pid_text = base.text_value(run / "pid")
    if pid_text and pid_text.isdecimal():
        if pid is not None and pid != int(pid_text):
            print("PID_WARNING: pair.json and pid file disagree", pid, pid_text)
        pid = int(pid_text)
    process = base.process_status(pid, run)
    exit_code = base.text_value(run / "exit_code")
    print("PROCESS:", json.dumps(process, sort_keys=True))
    print("EXIT_CODE:", exit_code if exit_code is not None else "not recorded")
    print("TIMING:", json.dumps(base.elapsed_status(base.text_value(run / "started_at"),
                                                   base.text_value(run / "finished_at"))))
    anchor = False
    try:
        info = base.identity(run / "snap/initial_weights.pth")
        anchor = info["size"] > 0
        print("ANCHOR_CHECKPOINT:", json.dumps(info, sort_keys=True))
    except (OSError, ValueError) as error:
        print("ANCHOR_CHECKPOINT_MISSING_OR_UNREADABLE:", base.bounded(error))
    print("PROBE_BOUNDARY: stops inside fourth GradScaler.update after its event; caller scheduler/zero_grad "
          "may not run. No complete first task, LAST/final checkpoint, 21-file set, or score matrix expected.")
    passed = audit_status(base, run, True, exit_code)
    log = base.log_status(run / "run.log")
    if "error" in log:
        print("LOG_UNAVAILABLE:", base.bounded(log["error"]))
    print("LOG_TAIL: last 30 records, each <=500 characters")
    for line in log["tail"]:
        print(line)
    failed = (entry.get("state") in ("not_launched", "launch_failed")
              or (exit_code is not None and exit_code != "0")
              or (exit_code == "0" and (not passed or not anchor))
              or (pid is not None and process["state"] in ("absent", "zombie", "pid_reused_or_unverified")
                  and exit_code is None))
    print("PROBE_STATE:", "FAILED_OR_INCOMPLETE" if failed else
          "COMPLETED_INSTRUMENTATION_ONLY" if passed and anchor else "RUNNING_OR_PENDING")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, type=Path)
    args = parser.parse_args()
    try:
        base = load_base()
        pair = args.pair.resolve()
        manifest = base.read_json(pair / "pair.json")
        if manifest.get("kind") not in ("SCoT-dual-amp-probe", "SCoT-dual-smoke"):
            raise ValueError("Unexpected AMP pair kind")
        if set(manifest["variants"]) != {"public", "paper"} or manifest.get("tasks") != base.TASKS:
            raise ValueError("Unexpected variants or official task sequence")
        probe_only = manifest["kind"] == "SCoT-dual-amp-probe"
        if manifest.get("mode") != ("original-probe" if probe_only else "fixed-smoke"):
            raise ValueError("Pair mode/kind mismatch; use original status for old runs")
        print("PAIR:", pair, "PREPARATION:", manifest["preparation"], "RUNTIME:", manifest["runtime"])
        print("EXECUTION_CONDITION:", manifest.get("execution_condition"))
        print("PAIR_STATE:", manifest.get("state"), "ERROR:", base.bounded(manifest.get("error", "none")))
        print("STATUS_MUTATION: none; old runs and live jobs preserved")
        failed = manifest.get("state") == "launch_failed"
        for name in ("public", "paper"):
            entry = manifest["variants"][name]
            try:
                if probe_only:
                    failed = probe_status(base, name, entry, pair) or failed
                else:
                    result = base.variant_status(name, entry, pair)
                    passed = audit_status(base, result["run"], False, result["exit_code"])
                    failed = result["failed"] or (result["exit_code"] == "0" and not passed) or failed
                    print("LEARNING_ACCEPTANCE: NOT established by status; parameter-change/finite/reload gates required")
            except (OSError, ValueError, KeyError, TypeError) as error:
                failed = True
                print("VARIANT_EVIDENCE_ERROR:", name, base.bounded(error))
        base.gpu_status()
        print("FULL_TRAINING: not authorized by this status command")
        return 1 if failed else 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("STATUS_ERROR:", str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
