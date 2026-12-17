"""Read completed SCoT smoke logs and compare saved weights on CPU; never train."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


CHECKPOINT_PROBE = r'''
import json, sys, torch
from pathlib import Path
torch.set_num_threads(1)
snap = Path(sys.argv[1])
names = ("initial_weights.pth", "q_recognition_LAST.pth", "final_model_tv.pth")
def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
before = {name: identity(snap / name) for name in names}
anchor = torch.load(str(snap / names[0]), map_location="cpu", weights_only=True, mmap=True)
if not anchor or not all(isinstance(x, torch.Tensor) for x in anchor.values()):
    raise ValueError("Anchor is not a nonempty tensor state dictionary")
anchor_nonfinite = [k for k, v in anchor.items()
    if v.is_floating_point() and not torch.isfinite(v).all().item()]
print("CPU_RUNTIME:", json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__)), flush=True)
print("ANCHOR:", json.dumps(dict(keys=len(anchor), nonfinite_key_count=len(anchor_nonfinite),
    nonfinite_key_examples=anchor_nonfinite[:8])), flush=True)
for name in names[1:]:
    state = torch.load(str(snap / name), map_location="cpu", weights_only=True, mmap=True)
    if set(state) != set(anchor):
        raise ValueError("Checkpoint keys differ from anchor: " + name)
    changed = []
    nonfinite = []
    floating = 0
    for key, previous in anchor.items():
        current = state[key]
        if not isinstance(current, torch.Tensor) or current.shape != previous.shape or current.dtype != previous.dtype:
            raise ValueError("Checkpoint tensor contract differs: " + name + ":" + key)
        if current.is_floating_point():
            floating += 1
            if not torch.isfinite(current).all().item():
                nonfinite.append(key)
            if not torch.equal(previous, current):
                changed.append(key)
    print("CHECKPOINT_DELTA:", json.dumps(dict(checkpoint=name,
        reference=names[0], floating_keys=floating,
        changed_floating_keys=len(changed), changed_key_examples=changed[:8],
        nonfinite_key_count=len(nonfinite), nonfinite_key_examples=nonfinite[:8],
        interpretation="Exact saved floating-tensor differences; not gradient/scaler history or model-quality proof")), flush=True)
    del state
if before != {name: identity(snap / name) for name in names}:
    raise RuntimeError("Checkpoint changed during diagnosis; discard this observation")
assert not torch.cuda.is_initialized(), "Unexpected CUDA initialization"
print("CPU_ONLY_CHECKPOINT_PROBE_COMPLETE", flush=True)
'''


def log_evidence(path):
    """Retain first/last loss and LR records per task, plus bounded warnings."""
    tasks = {}
    task = "before-first-task"
    warnings = []
    warning_count = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            text = line.strip()
            match = re.search(r'Now is task\s+"\s*(q_\w+)\s*"', text)
            if match:
                task = match.group(1)
            loss = text.startswith("Loss:")
            progress = re.search(r'\bEpoch\s+\d+\s*\|\s*LR\s+', text)
            if loss or progress:
                item = tasks.setdefault(task, {"loss_records": 0, "progress_records": 0})
                kind = "loss" if loss else "progress"
                item[kind + "_records"] += 1
                item.setdefault("first_" + kind, text[:700])
                item["last_" + kind] = text[:700]
            if any(token in text for token in (
                    "Warning", "warning", "overflow", "GradScaler", "Traceback",
                    "Missing keys:", "Unexpected keys:")):
                warning_count += 1
                if len(warnings) < 12:
                    warnings.append(text[:1200])
    return dict(tasks=tasks, warning_records=warning_count, first_warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    args = parser.parse_args()
    pair = args.pair.resolve()
    record = json.loads((pair / "pair.json").read_text())
    if record.get("kind") != "SCoT-dual-smoke" or set(record["variants"]) != {"public", "paper"}:
        raise ValueError("Unexpected pair manifest")
    runtime = record["runtime"]
    environment = dict(os.environ)
    for key in list(environment):
        if key.startswith("PYTHON"):
            environment.pop(key)
    environment.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("PAIR:", pair, "RUNTIME:", runtime, flush=True)
    print("READ_ONLY_CPU: no training, generation, GPU allocation, checkpoint writes or environment changes", flush=True)
    failed = False
    for name in ("public", "paper"):
        run = Path(record["variants"][name]["run"])
        if run.resolve() != pair / name:
            raise ValueError("Variant is outside its pair")
        if (run / "exit_code").read_text().strip() != "0":
            raise ValueError("Refuse unfinished or failed run: " + name)
        print("\n==", name, flush=True)
        evidence = log_evidence(run / "run.log")
        for task, values in evidence["tasks"].items():
            print("TRAIN_LOG:", json.dumps(dict(task=task, **values)), flush=True)
        print("WARNING_RECORDS:", evidence["warning_records"], flush=True)
        for warning in evidence["first_warnings"]:
            print("LOG_WARNING:", warning, flush=True)
        result = subprocess.run([runtime, "-I", "-B", "-u", "-c", CHECKPOINT_PROBE,
                                 str(run / "snap")], env=environment)
        print("CHECKPOINT_PROBE_EXIT:", result.returncode, flush=True)
        failed = failed or result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
