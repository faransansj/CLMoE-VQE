"""Inspect a SCoT smoke pair without launching work or modifying its runs.

The only mutation is pair/initialization-comparison.json, written once after both
native initial-save markers and a successful CPU deserialization. Existing
comparison evidence is reused only while both checkpoint identities are unchanged.
"""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import zipfile


TASKS = ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count",
         "q_action", "q_color", "q_type", "q_subcategory", "q_causal"]
INITIAL_MARKER = "Intial model weights stored at"
COMPARE = r'''
import json, sys, torch
from collections.abc import Mapping
torch.set_num_threads(1)
a = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
if not isinstance(a, Mapping) or not isinstance(b, Mapping):
    raise TypeError("Initial checkpoints must be native state dictionaries")
if not all(isinstance(k, str) for k in a) or not all(isinstance(k, str) for k in b):
    raise TypeError("State dictionary keys must be strings")
counts = dict(missing_public=0, missing_paper=0, dtype=0, shape=0, tensor=0)
examples = []
def mismatch(kind, key):
    counts[kind] += 1
    if len(examples) < 20:
        examples.append(dict(kind=kind, key=key))
for key in sorted(set(a) | set(b)):
    if key not in a:
        mismatch("missing_public", key)
        continue
    if key not in b:
        mismatch("missing_paper", key)
        continue
    x, y = a[key], b[key]
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("Non-tensor state value: " + key)
    if x.dtype != y.dtype:
        mismatch("dtype", key)
    elif x.shape != y.shape:
        mismatch("shape", key)
    elif not torch.equal(x, y):
        mismatch("tensor", key)
print(json.dumps(dict(exact_equal=not any(counts.values()),
    public_keys=len(a), paper_keys=len(b), mismatches=counts,
    mismatch_examples=examples, torch_version=torch.__version__,
    map_location="cpu", comparison="all keys, dtypes, shapes, torch.equal tensors")))
'''


def bounded(value, limit=1200):
    value = str(value)
    return value if len(value) <= limit else value[:limit] + " ... [truncated]"


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def text_value(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return stream.read(512).strip() or "EMPTY"
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as error:
        return "UNREADABLE: " + str(error)


def identity(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Not a regular checkpoint: " + str(path))
    return dict(path=str(path.resolve()), device=info.st_dev, inode=info.st_ino,
                size=info.st_size, mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def log_status(path):
    """Scan bounded chunks, including tqdm carriage returns, without retaining logs."""
    tail = deque(maxlen=30)
    counts = Counter()
    initial = False
    final = False
    pending = ""

    def consume(line):
        nonlocal initial, final
        if not line.strip():
            return
        tail.append(bounded(line, 500))
        initial = initial or INITIAL_MARKER in line
        final = final or "Final model saved at:" in line
        for cap in re.findall(r"Use only (\d+) data", line):
            counts["Use only " + cap + " data"] += 1
        if "Use memory loader" in line:
            counts["Use memory loader"] += 1
        if "Traceback (most recent call last):" in line:
            counts["traceback"] += 1
        if re.search(r"\bLoss(?:_[A-Za-z0-9]+)?\s*:?\s*[+-]?(?:nan|inf(?:inity)?)\b",
                     line, re.IGNORECASE):
            counts["nonfinite_loss_records"] += 1

    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                lines = re.split(r"[\r\n]", pending + chunk)
                pending = lines.pop()
                for line in lines:
                    consume(line)
                # Native log records are short; prevent a malformed line growing forever.
                if len(pending) > 65536:
                    consume(pending[:-1024])
                    pending = pending[-1024:]
            # A partially written final line is shown, but is not a save-complete marker.
            if pending:
                tail.append(bounded(pending, 500) + " [unterminated]")
        return dict(initial=initial, final=final, counts=dict(counts), tail=list(tail))
    except OSError as error:
        return dict(initial=False, final=False, counts={}, tail=[], error=str(error))


def matrix_status(path):
    try:
        matrix = read_json(path)
    except FileNotFoundError:
        return dict(state="missing; no stage saved yet", complete=False)
    except (OSError, ValueError) as error:
        return dict(state="unreadable/partial JSON", error=str(error), complete=False)
    if not isinstance(matrix, dict):
        return dict(state="invalid matrix object", complete=False)
    filled = []
    finite = 0
    covered = 0
    entries = 0
    invalid = 0
    unexpected = len(set(matrix) - set(TASKS))
    for i, task in enumerate(TASKS):
        row = matrix.get(task, {})
        if not isinstance(row, dict):
            invalid += 1
            continue
        entries += len(row)
        expected = set(TASKS[:i + 1])
        covered += len(set(row) & expected)
        unexpected += len(set(row) - expected)
        valid = True
        for value in row.values():
            is_finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            finite += int(is_finite)
            if not is_finite or not 0 <= value <= 100:
                invalid += 1
                valid = False
        if set(row) == expected and valid:
            filled.append(task)
    complete = set(matrix) == set(TASKS) and len(filled) == 10 and unexpected == 0
    result = dict(state="complete" if complete else "partial/invalid", complete=complete,
                  filled_stages=len(filled), last_filled_stage=filled[-1] if filled else None,
                  expected_entries_present=covered, expected_entries_total=55,
                  entries_in_known_stages=entries, finite_values=finite,
                  invalid_values_or_rows=invalid, unexpected_keys=unexpected)
    if complete:
        final = matrix[TASKS[-1]]
        peaks = {task: max(matrix[stage][task] for stage in TASKS[i:-1])
                 for i, task in enumerate(TASKS[:-1])}
        forgetting = {task: peaks[task] - final[task] for task in TASKS[:-1]}
        result.update(AP=math.fsum(final.values()) / 10,
                      Forget=math.fsum(forgetting.values()) / 9,
                      final_scores=final, per_task_forgetting=forgetting,
                      metric_note="native scores; max-prior forgetting, not final-inclusive maxima")
    return result


def process_status(pid, run):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return dict(state="not_started", pid=pid)
    try:
        proc = subprocess.run(["ps", "-p", str(pid), "-o", "stat=,etimes=,args="],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(state="unknown", pid=pid, error=str(error))
    if proc.returncode == 1 and not proc.stdout.strip():
        return dict(state="absent", pid=pid)
    if proc.returncode != 0:
        return dict(state="unknown", pid=pid, error=bounded(proc.stderr))
    fields = proc.stdout.strip().split(None, 2)
    if len(fields) != 3:
        return dict(state="unknown", pid=pid, detail=bounded(proc.stdout))
    state, elapsed, command = fields
    # The launcher's PID belongs to bash cmd.sh, not an arbitrary surviving PID.
    matches = str(run / "cmd.sh") in command
    return dict(state="zombie" if state.startswith("Z") else "running" if matches else "pid_reused_or_unverified",
                pid=pid, ps_stat=state, elapsed_seconds=elapsed, command=bounded(command))


def elapsed_status(started, finished):
    result = dict(started_at=started, finished_at=finished)
    if started:
        try:
            start = datetime.fromisoformat(started.replace("Z", "+00:00"))
            end = datetime.fromisoformat(finished.replace("Z", "+00:00")) if finished else datetime.now(timezone.utc)
            result["elapsed_seconds"] = round((end - start).total_seconds(), 1)
        except (ValueError, TypeError):
            result["elapsed_seconds"] = "unknown: invalid or timezone-free timestamp"
    return result


def variant_status(name, entry, pair):
    run = Path(entry["run"])
    if run.resolve() != (pair / name).resolve():
        raise ValueError("Variant run is outside its pair: " + name)
    print("\n==", name, "run=" + str(run), "manifest_state=" + str(entry.get("state")),
          "gpu_index=" + str(entry.get("gpu_index")), "gpu_uuid=" + str(entry.get("gpu_uuid")))
    pid_text = text_value(run / "pid")
    pid = entry.get("pid")
    if pid_text and pid_text.isdecimal():
        file_pid = int(pid_text)
        if pid is not None and pid != file_pid:
            print("PID_WARNING: pair.json and pid file disagree", pid, file_pid)
        pid = file_pid
    process = process_status(pid, run)
    print("PROCESS:", json.dumps(process, sort_keys=True))
    exit_text = text_value(run / "exit_code")
    print("TIMING:", json.dumps(elapsed_status(text_value(run / "started_at"), text_value(run / "finished_at"))))
    print("EXIT_CODE:", exit_text if exit_text is not None else "not recorded")
    log = log_status(run / "run.log")
    matrix = matrix_status(run / "snap/results_matrix.json")
    print("MATRIX:", json.dumps(matrix, sort_keys=True))
    present = []
    missing = []
    damaged = []
    names = ["initial_weights.pth"] + [task + "_LAST.pth" for task in TASKS]
    names += [task + "_ft.pth" for task in TASKS[:-1]] + ["final_model_tv.pth"]
    for filename in names:
        try:
            info = identity(run / "snap" / filename)
            (present if info["size"] > 0 else damaged).append(filename)
        except FileNotFoundError:
            missing.append(filename)
        except (OSError, ValueError) as error:
            damaged.append(filename + ": " + str(error))
    print("CHECKPOINTS: anchor=%s LAST=%d/10 ft=%d/9 final=%s" % (
        "initial_weights.pth" in present, sum(n.endswith("_LAST.pth") for n in present),
        sum(n.endswith("_ft.pth") for n in present), "final_model_tv.pth" in present))
    print("CHECKPOINT_MISSING:", ", ".join(missing) or "none")
    print("CHECKPOINT_EMPTY_OR_UNREADABLE:", bounded(", ".join(damaged)) or "none")
    print("CHECKPOINT_NOTE: nonempty file presence is not deserialization or reload verification")
    print("NATIVE_MARKERS:", json.dumps(dict(initial_save_complete=log["initial"],
        final_save_complete=log["final"], counts=log["counts"]), sort_keys=True))
    print("CAP_NOTE: native 'Use only 160 data' is shared by train/replay loaders; "
          "it alone cannot identify replay. 'Use memory loader' records replay use; 100 is evaluation cap.")
    try:
        cuda = read_json(run / "cuda-memory.json")
        print("CUDA_ALLOCATOR_PEAKS:", bounded(json.dumps(cuda, sort_keys=True)))
    except FileNotFoundError:
        print("CUDA_ALLOCATOR_PEAKS: not recorded yet (written after successful native return)")
    except (OSError, ValueError) as error:
        print("CUDA_ALLOCATOR_PEAKS: unreadable/partial:", bounded(error))
    failed = entry.get("state") in ("launch_failed", "not_launched") or (exit_text is not None and exit_text != "0")
    failed = failed or (pid is not None and process["state"] in ("absent", "zombie", "pid_reused_or_unverified") and exit_text is None)
    numerically_invalid = log["counts"].get("nonfinite_loss_records", 0) > 0
    complete = (exit_text == "0" and matrix["complete"] and not missing and not damaged
                and log["initial"] and log["final"])
    if numerically_invalid:
        state = "NONFINITE_LOSS_OBSERVED; training gate not passed"
    elif failed:
        state = "FAILED_OR_INTERRUPTED; inspect exit/log evidence"
    elif complete:
        state = "COMPLETED_NATIVE_SMOKE; checkpoint reload/evaluation remains a separate gate"
    elif exit_text == "0":
        state = "INCOMPLETE_ARTIFACTS despite exit 0"
    elif process["state"] == "running":
        state = "RUNNING" if log["initial"] else "STARTING; initial save not complete"
    else:
        state = "STARTUP_OR_UNKNOWN; not completed"
    print("STATE:", state)
    print("LOG_TAIL: last 30 records, each <=500 characters (including tqdm CR records)")
    if "error" in log:
        print("LOG_UNAVAILABLE:", bounded(log["error"]))
    for line in log["tail"]:
        print(line)
    return dict(run=run, log=log, failed=failed or numerically_invalid, pid=pid, exit_code=exit_text,
                process_state=process["state"])


def compare_initialization(pair, manifest, variants):
    print("\n== INITIALIZATION_COMPARISON (exact tensors, not file-byte equality or model quality)")
    destination = pair / "initialization-comparison.json"
    paths = {name: status["run"] / "snap/initial_weights.pth" for name, status in variants.items()}
    try:
        identities = {name: identity(path) for name, path in paths.items()}
    except (OSError, ValueError) as error:
        print("INITIAL_COMPARISON_PENDING_OR_FAILED:", bounded(error))
        if destination.exists():
            print("CHANGED_EVIDENCE: existing record cannot be reused; original checkpoints unavailable")
        return
    if destination.exists():
        try:
            record = read_json(destination)
            if record.get("files") != identities or record.get("runtime") != manifest["runtime"]:
                print("CHANGED_EVIDENCE: original file identity/size/mtime/runtime differs; immutable record not reused")
            elif any(value["failed"] or not value["log"]["initial"] for value in variants.values()):
                print("INITIAL_COMPARISON_NOT_SUCCESS: failed run or missing native save marker; historical record retained")
            else:
                print("INITIAL_COMPARISON_REUSED:", bounded(json.dumps(record, sort_keys=True), 5000))
        except (OSError, ValueError, AttributeError) as error:
            print("INITIAL_COMPARISON_INVALID_RECORD: immutable record retained:", bounded(error))
        return
    if any(value["failed"] for value in variants.values()):
        print("INITIAL_COMPARISON_FAILED_RUN: no comparison record written")
        return
    if any(value["exit_code"] is None and value["process_state"] != "running"
           for value in variants.values()):
        print("INITIAL_COMPARISON_PENDING: live native run or successful exit must be observable")
        return
    if any(not value["log"]["initial"] for value in variants.values()):
        print("INITIAL_COMPARISON_PENDING: both newline-terminated native initial-save markers required")
        return
    if any(value["size"] == 0 for value in identities.values()):
        print("INITIAL_COMPARISON_PENDING: empty checkpoint; no record written")
        return
    try:
        for path in paths.values():
            # Native torch.save uses ZIP; central directory exists only after closing.
            with zipfile.ZipFile(str(path)) as archive:
                if not archive.namelist():
                    raise ValueError("Empty checkpoint archive: " + str(path))
        preparation = read_json(Path(manifest["preparation"]) / "manifest.json")
        runtime = preparation["runtime"]["executable"]
        if runtime != manifest["runtime"]:
            raise ValueError("Pair runtime differs from preparation runtime")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("INITIAL_COMPARISON_LOADING: native runtime, CPU only; both complete state dictionaries")
        result = subprocess.run([runtime, "-c", COMPARE, str(paths["public"]), str(paths["paper"])],
            cwd=str(pair), env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=600)
        if result.returncode != 0:
            print("INITIAL_COMPARISON_FAILED: native CPU loader exit", result.returncode,
                  bounded(result.stderr[-3000:], 3000))
            return
        comparison = json.loads(result.stdout)
        if identities != {name: identity(path) for name, path in paths.items()}:
            print("INITIAL_COMPARISON_PENDING: checkpoints changed while reading; no record written")
            return
        # Recheck the launcher's outcome after a potentially long CPU load.
        for value in variants.values():
            code = text_value(value["run"] / "exit_code")
            if code is not None and code != "0":
                print("INITIAL_COMPARISON_FAILED_RUN: process failed during comparison; no record written")
                return
            if code is None and process_status(value["pid"], value["run"])["state"] != "running":
                print("INITIAL_COMPARISON_PENDING_OR_FAILED: native process no longer verified; no record written")
                return
        record = dict(kind="SCoT-initial-tensor-comparison", created_at=datetime.now(timezone.utc).isoformat(),
                      runtime=runtime, files=identities, **comparison)
        try:
            with destination.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
        except FileExistsError:
            print("INITIAL_COMPARISON_CONCURRENT: another status created the record; not overwritten")
            return
        print("INITIAL_COMPARISON_SAVED:", destination)
        print("INITIAL_COMPARISON_RESULT:", json.dumps(comparison, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, subprocess.TimeoutExpired) as error:
        print("INITIAL_COMPARISON_PENDING_OR_FAILED: no record written:", bounded(error))


def gpu_status():
    print("\n== CURRENT GPU STATE (query only; no allocation, selection, or process termination)")
    for label, query in (
        ("GPU_INVENTORY", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu"),
        ("COMPUTE_APPS", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory"),
    ):
        try:
            result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            print(label + ":", "exit=" + str(result.returncode))
            print(bounded(result.stdout or result.stderr or "none", 12000))
        except (OSError, subprocess.TimeoutExpired) as error:
            print(label + "_UNAVAILABLE:", bounded(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, type=Path, help="Pair directory containing pair.json")
    arguments = parser.parse_args()
    pair = arguments.pair.resolve()
    try:
        manifest = read_json(pair / "pair.json")
        if manifest.get("kind") != "SCoT-dual-smoke" or manifest.get("tasks") != TASKS:
            raise ValueError("Unexpected pair kind or official task sequence")
        if set(manifest["variants"]) != {"public", "paper"}:
            raise ValueError("Expected exactly public and paper variants")
        print("PAIR:", pair, "PREPARATION:", manifest["preparation"], "RUNTIME:", manifest["runtime"])
        print("PAIR_STATE:", manifest.get("state"), "ERROR:", bounded(manifest.get("error", "none")))
        print("STATUS_MUTATION: only initialization-comparison.json may be created; never overwritten")
        variants = {name: variant_status(name, manifest["variants"][name], pair)
                    for name in ("public", "paper")}
        gpu_status()
        compare_initialization(pair, manifest, variants)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("STATUS_ERROR:", bounded(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
