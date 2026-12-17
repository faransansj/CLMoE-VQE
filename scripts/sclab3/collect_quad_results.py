"""Validate the completed QUAD port pilot and package small provenance files."""
from collections import deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from collect_er_results import TASKS, summarize


def collect(run):
    assert (run / "exit_code").read_text().strip() == "0"
    matrix = json.loads((run / "snap/results_matrix.json").read_text())
    with (run / "run.log").open(errors="replace") as stream:
        log_tail = "".join(deque(stream, maxlen=200))
    report = summarize(matrix, log_tail)
    manifest = json.loads((run / "manifest.json").read_text())
    argv = manifest["native_train_argv"]
    for flag, value in (("--epochs", "3"), ("--batch_size", "40"), ("--optim", "adamw"),
        ("--lr", "1e-4"), ("--lwf_lambda", "0.1"), ("--m_size", "5000"),
        ("--type_dist", "paper_acd"), ("--model_name", "distill_t5"),
        ("--same_mem_category", "obj_match"), ("--proto_type", "both"), ("--comp_cate", "G-1")):
        assert argv[argv.index(flag) + 1] == value, flag
    assert all(flag in argv for flag in ("--from_scratch", "--memory", "--share_img_input"))
    assert "--train_topk" not in argv and "--valid_topk" not in argv
    assert "--load" not in argv and "--checkpoint" not in argv
    patch_hash = hashlib.sha256((run / "source.patch").read_bytes()).hexdigest()
    assert patch_hash == manifest["source_patch_sha256"] == "dd665ef1ead8ce8aa0e61bd5c50cd03815a7e08fefb61259b31cceb2f0631bf1"
    assert manifest["revision"] == "14b1feb21bf57342bcde17b13bedd8d76465e21d"
    started = datetime.fromisoformat((run / "started_at").read_text().strip())
    finished = datetime.fromisoformat((run / "finished_at").read_text().strip())
    assert finished > started
    peak = json.loads((run / "cuda-memory.json").read_text())
    allocated, reserved = peak["max_memory_allocated_bytes"], peak["max_memory_reserved_bytes"]
    assert isinstance(allocated, int) and isinstance(reserved, int) and 0 < allocated <= reserved
    checkpoints = {task: (run / "snap" / (task + "_LAST.pth")).stat().st_size for task in TASKS}
    assert all(size > 0 for size in checkpoints.values())
    report.update(source_run=str(run), duration_seconds=(finished - started).total_seconds(),
        source_patch_sha256=patch_hash, checkpoint_bytes=checkpoints,
        scope="Single-seed paper_acd port pilot; not unchanged author-code or exact paper-setting reproduction",
        cuda_allocator_peak=peak, peak_allocated_GiB=allocated / 2**30, peak_reserved_GiB=reserved / 2**30,
        memory_scope="Training worker PyTorch allocator; excludes non-PyTorch CUDA allocations",
        checkpoint_reload_scope="Included reload-verification.json verifies the preceding smoke checkpoint, not the full checkpoint")
    files = {"results_matrix.json": run / "snap/results_matrix.json"}
    for name in ("manifest.json", "cmd.sh", "pip-freeze.txt", "gpu.txt", "gpu-inventory.txt",
        "source.patch", "reload-verification.json", "started_at", "finished_at", "exit_code",
        "cuda-memory.json", "preflight-model-config.json", "measure_cuda_memory.py", "launch_quad_full.py"):
        files[name] = run / name
    collector = Path(__file__).resolve()
    files[collector.name] = collector
    files["collect_er_results.py"] = collector.with_name("collect_er_results.py")
    assert sum(path.stat().st_size for path in files.values()) < 5 * 1024**2
    out = Path(tempfile.mkdtemp(prefix="quad-collect-", dir=str(run.parent)))
    for name, path in files.items():
        shutil.copyfile(path, out / name)
    (out / "run-log-last200.txt").write_text(log_tail)
    (out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in out.iterdir()}
    (out / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2) + "\n")
    bundle = out.with_suffix(".tar.gz")
    with tarfile.open(str(bundle), "x:gz") as archive:
        for path in sorted(out.iterdir()):
            archive.add(str(path), arcname=path.name, recursive=False)
    print("METRIC_CHECK_PASS AP={:.6f} Forget={:.6f}".format(report["AP"], report["Forget"]))
    print("DURATION_SECONDS", report["duration_seconds"])
    print("PYTORCH_PEAK_GIB allocated={} reserved={}".format(report["peak_allocated_GiB"], report["peak_reserved_GiB"]))
    for task in TASKS:
        print("TASK", task, "final", report["final_scores"][task],
              "prior_max", report["prior_maxima"].get(task), "forget", report["per_task_forgetting"].get(task))
    print("SOURCE_PATCH_SHA256", patch_hash)
    print("BUNDLE", bundle)
    print("BUNDLE_BYTES", bundle.stat().st_size)
    print("BUNDLE_SHA256", hashlib.sha256(bundle.read_bytes()).hexdigest())
    print("Existing run unchanged; checkpoints and full run.log are not in the bundle.")
    return bundle


def main():
    run = Path.home() / "midori/runs/quad-paper-full-20261029-095229-006161"
    assert run.parent.resolve() == Path("/data/midori/runs")
    collect(run)


if __name__ == "__main__":
    main()
