"""Validate completed ER metrics and package small provenance files, not checkpoints."""
from collections import deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

TASKS = ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count",
         "q_action", "q_color", "q_type", "q_subcategory", "q_causal"]


def summarize(matrix, log_tail):
    assert set(matrix) == set(TASKS), "Incomplete task matrix"
    for i, task in enumerate(TASKS):
        assert set(matrix[task]) == set(TASKS[:i + 1]), "Unexpected score coverage: " + task
        assert all(math.isfinite(v) and 0 <= v <= 100 for v in matrix[task].values())
    final = matrix[TASKS[-1]]
    peaks = {task: max(matrix[stage][task] for stage in TASKS[i:-1])
             for i, task in enumerate(TASKS[:-1])}
    forgetting = {task: peaks[task] - final[task] for task in TASKS[:-1]}
    ap = math.fsum(final.values()) / len(TASKS)
    af = math.fsum(forgetting.values()) / (len(TASKS) - 1)
    for label, value in (("accuracy", ap), ("forget", af)):
        matches = re.findall(r"^\*\*\* Avg " + label + r" \*\*\*\s+(\S+)\s*$", log_tail, re.MULTILINE)
        assert len(matches) == 1, "Missing or ambiguous trainer metric: " + label
        assert math.isclose(value, float(matches[0]), rel_tol=0, abs_tol=1e-9), label
    return {"AP": ap, "Forget": af, "final_scores": final, "prior_maxima": peaks,
            "per_task_forgetting": forgetting, "trainer_metrics_match": True}


def main():
    run = Path.home() / "midori/runs/er-full-20261027-211948-591833"
    assert run.parent.resolve() == Path("/data/midori/runs")
    assert (run / "exit_code").read_text().strip() == "0"
    matrix = json.loads((run / "snap/results_matrix.json").read_text())
    with (run / "run.log").open(errors="replace") as stream:
        tail = "".join(deque(stream, maxlen=200))
    report = summarize(matrix, tail)
    manifest = json.loads((run / "manifest.json").read_text())
    argv = manifest["argv"]
    assert argv[argv.index("--epochs") + 1] == "3"
    assert "--train_topk" not in argv and "--valid_topk" not in argv
    patch_hash = hashlib.sha256((run / "source.patch").read_bytes()).hexdigest()
    assert patch_hash == manifest["source_patch_sha256"]
    started = datetime.fromisoformat((run / "started_at").read_text().strip())
    finished = datetime.fromisoformat((run / "finished_at").read_text().strip())
    checkpoints = {task: (run / "snap" / (task + "_LAST.pth")).stat().st_size for task in TASKS}
    assert all(size > 0 for size in checkpoints.values())
    report.update(source_run=str(run), duration_seconds=(finished - started).total_seconds(),
                  source_patch_sha256=patch_hash, checkpoint_bytes=checkpoints,
                  scope="Single-seed public-code pilot; not exact paper-setting reproduction",
                  peak_VRAM="Not measured; spot observations are not peaks")
    out = Path(tempfile.mkdtemp(prefix="er-collect-", dir=str(run.parent)))
    files = {"results_matrix.json": run / "snap/results_matrix.json"}
    for name in ("manifest.json", "cmd.sh", "pip-freeze.txt", "gpu.txt", "gpu-inventory.txt",
                 "source.patch", "reload-verification.json", "started_at", "finished_at", "exit_code"):
        files[name] = run / name
    assert sum(path.stat().st_size for path in files.values()) < 5 * 1024**2
    for name, path in files.items():
        shutil.copyfile(path, out / name)
    (out / "run-log-last200.txt").write_text(tail)
    (out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "collect_er_results.py").write_bytes(Path(__file__).read_bytes())
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in out.iterdir()}
    (out / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2) + "\n")
    bundle = out.with_suffix(".tar.gz")
    with tarfile.open(str(bundle), "x:gz") as archive:
        for path in sorted(out.iterdir()):
            archive.add(str(path), arcname=path.name, recursive=False)
    print("METRIC_CHECK_PASS AP={:.6f} Forget={:.6f}".format(report["AP"], report["Forget"]))
    print("DURATION_SECONDS", report["duration_seconds"])
    for task in TASKS:
        print("TASK", task, "final", report["final_scores"][task],
              "prior_max", report["prior_maxima"].get(task),
              "forget", report["per_task_forgetting"].get(task))
    print("SOURCE_PATCH_SHA256", patch_hash)
    print("BUNDLE", bundle)
    print("BUNDLE_BYTES", bundle.stat().st_size)
    print("BUNDLE_SHA256", hashlib.sha256(bundle.read_bytes()).hexdigest())
    print("Existing run unchanged; checkpoints and full run.log are not in the bundle.")


if __name__ == "__main__":
    main()
