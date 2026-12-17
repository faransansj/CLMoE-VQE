#!/usr/bin/env python3
"""Protocol D native-entrypoint runner, provenance and fresh-process reload gate.

One GPU sbatch per run. No downloading, training-loop replacement or automatic
submission. --preparation may repeat to combine independent successful assets
from partial preparation/retry reports. Full runs require all three completed
CIFAR smoke runs made with identical source/patch/overlay/environment.
--variant oracle|random|uniform evaluates only full ours A20/V5 seed1993 and
writes a separate exclusive ablations/<variant> directory.
"""
import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

from prepare_sema_configs import REVISION, load_json, load_manifest, save_json, sha256
from collect_sema import (require, validate_run, validate_stages, checkpoint_evidence,
                          native_checkpoint_evidence, resource_summary)


def verify_inventory(root, files):
    root = Path(root)
    require(root.is_dir() and files, "Missing/empty asset inventory: " + str(root))
    for relative, info in files.items():
        path = root / relative
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "Unsafe inventory member")
        require(path.is_file() and path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"],
                "Asset identity mismatch: " + str(path))
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    require(actual == set(files), "Asset inventory has unrecorded/missing files: " + str(root))


def successful_assets(paths, required):
    selected, receipts = {}, []
    for path in paths:
        report = load_json(path)
        require(report.get("phase") == "prepare", "Only actual CPU prepare reports prove readiness")
        receipts.append({"path": str(path.resolve()), "sha256": sha256(path)})
        for name, item in report.get("assets", {}).items():
            if name not in required or item.get("ok") is not True:
                continue
            if name in selected:
                require(selected[name] == item, "Conflicting successful asset records: " + name)
            selected[name] = item
    require(set(selected) == set(required), "Missing successful per-setting assets: " + ", ".join(sorted(set(required) - set(selected))))
    return selected, receipts


def source_identity(source, prepared, patch, repo):
    archive = Path(prepared["archive"])
    require(prepared["revision"] == REVISION and sha256(archive) == prepared["archive_sha256"], "Pinned source archive changed")
    require(prepared.get("execution_patch_applied") is False, "Preparation must describe the unmodified export")
    patch_text = patch.read_text()
    changed = re.findall(r"^\+\+\+ b/(.+)$", patch_text, flags=re.MULTILINE)
    require(changed and len(changed) == len(set(changed)), "Invalid execution patch paths")
    require(all(name in prepared["files"] and ".." not in Path(name).parts for name in changed), "Patch modifies an unrecorded native file")
    expected = {name: info["sha256"] for name, info in prepared["files"].items()}
    with tarfile.open(archive) as tar, tempfile.TemporaryDirectory(prefix="sema-native-patch-") as temporary:
        require(tar.pax_headers.get("comment") == REVISION, "Source tar does not identify pinned commit")
        root = Path(temporary)
        # Reconstruct only patch inputs from the immutable archive, never mutate
        # the supplied native tree or trust an arbitrary pre-patched source.
        for name in changed:
            member = tar.getmember(name)
            require(member.isfile(), "Patch input is not a regular source file")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
            require(sha256(target) == expected[name], "Preparation source inventory differs from pinned archive")
        applied = subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],
                                 cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        require(applied.returncode == 0, "Cannot reconstruct exact execution patch: " + applied.stdout)
        for name in changed:
            expected[name] = sha256(root / name)
    for name, digest in expected.items():
        require(sha256(source / name) == digest, "Native source/patch mismatch: " + name)
    python_files = {str(path.relative_to(source)) for path in source.rglob("*.py")}
    require(python_files == {name for name in expected if name.endswith(".py")}, "Unrecorded executable Python source")
    overlays = {}
    for package in ("ours_core", "ours_sema"):
        files = sorted((repo / package).rglob("*.py"))
        require(files, "Missing overlay package: " + package)
        for path in files:
            overlays[str(path.relative_to(repo))] = sha256(path)
    for filename in ("prepare_sema_configs.py", "run_sema.py", "collect_sema.py"):
        path = Path(__file__).parent / filename
        overlays["scripts/yonsei_dc1/ours/" + filename] = sha256(path)
    return {"source_revision": REVISION, "source_archive_sha256": prepared["archive_sha256"],
            "source_files": expected, "patch_sha256": sha256(patch), "overlay_files": overlays}


def readiness(args, spec):
    required = {"source", spec["dataset_asset"], spec["model_asset"]}
    assets, receipts = successful_assets(args.preparation, required)
    identity = source_identity(args.source, assets["source"], args.patch, args.repo)
    data = assets[spec["dataset_asset"]]
    expected_data = args.work_root / "data/sema" / ("cifar-100-python" if spec["dataset_asset"] == "cifar100" else spec["dataset_asset"])
    require(Path(data["path"]).resolve() == expected_data.resolve(), "Dataset path differs from SEMA_DATA_ROOT")
    require(data["classes"] == {"train": spec["classes"], "test": spec["classes"]}, "Dataset class counts differ")
    require(all(type(data["images"][split]) is int and data["images"][split] > 0 for split in ("train", "test")), "Empty dataset")
    verify_inventory(expected_data, data["files"])
    require(sha256(data["archive"]) == data["archive_sha256"], "Dataset archive changed")
    identity["dataset"] = {"asset": spec["dataset_asset"], **data}
    model = assets[spec["model_asset"]]
    require(model["feature_dim"] == 768, "Wrong ViT feature dimension")
    receipt = model["download"]
    if "snapshot" in receipt:
        verify_inventory(Path(receipt["snapshot"]), model["files"])
    else:
        path = Path(receipt["path"])
        info = model["files"][path.name]
        require(path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"], "Base checkpoint identity changed")
    identity["model"] = {"asset": spec["model_asset"], **model}
    identity["preparation_reports"] = receipts
    require(sys.version_info[:2] == (3, 11), "SEMA requires Python3.11")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy")}
    for name, expected in {"torch": "2.0.0", "torchvision": "0.15.1", "timm": "0.9.8", "numpy": "1.24.3"}.items():
        require(versions[name].split("+")[0] == expected, "Wrong environment package: " + name)
    freeze_command = ["uv", "pip", "freeze", "--python", sys.executable]
    identity.update(python=sys.version, python_executable=sys.executable, package_versions=versions,
                    environment_freeze_argv=freeze_command,
                    environment_freeze=subprocess.check_output(freeze_command, text=True))
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Exactly one allocated GPU required")
    device = torch.cuda.get_device_properties(0)
    identity["gpu"] = {"name": device.name, "total_memory_bytes": device.total_memory,
                       "compute_capability": [device.major, device.minor],
                       "torch_cuda": torch.version.cuda,
                       "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"], text=True)}
    return identity


def child_environment(args):
    environment = os.environ.copy()
    environment.update(SEMA_DATA_ROOT=str(args.work_root / "data/sema"),
                       HF_HOME=str(args.work_root / "hf_cache"), TORCH_HOME=str(args.work_root / "torch_cache"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
                       PYTHONPATH=os.pathsep.join((str(args.source), str(args.repo))))
    site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    libraries = [site / "torch/lib", *sorted((site / "nvidia").glob("*/lib"))]
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        [*(str(path) for path in libraries), environment.get("LD_LIBRARY_PATH", "")])
    # SLURM's visibility is inherited untouched; never manufacture GPU IDs.
    return environment


def subprocess_record(argv, cwd, environment, log):
    started = time.time()
    with log.open("x") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        returncode = process.wait()
    return {"argv": argv, "cwd": str(cwd), "pid": process.pid, "returncode": returncode,
            "started_at": started, "ended_at": time.time(), "log": str(log)}


def smoke_gate(manifest, root, identity, manifest_dir):
    proofs = []
    for spec in manifest["runs"]:
        if spec["scope"] != "smoke":
            continue
        directory = root / spec["run_id"]
        config = load_json(manifest_dir / spec["config"])
        validate_run(directory, spec, config)
        proof = load_json(directory / "provenance.json")
        for key in ("source_revision", "source_archive_sha256", "source_files", "patch_sha256", "overlay_files", "environment_freeze"):
            require(proof["identity"][key] == identity[key], "Smoke gate code/environment differs: " + key)
        proofs.append({"run_id": spec["run_id"], "provenance_sha256": sha256(directory / "provenance.json")})
    require(len(proofs) == 3, "All three independent CIFAR smokes are required")
    return proofs


def refresh(root):
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            os.utime(Path(base) / name, follow_symlinks=False)
    os.utime(root, follow_symlinks=False)


def run_ablation(args, manifest, spec, config, identity, environment):
    require(spec["method"] == "ours" and spec["scope"] == "main" and spec["seed"] == 1993 and spec["setting"] in ("A20", "V5"),
            "Only full ours A20/V5 seed1993 has approved routing ablations")
    parent_dir = Path(spec["run_dir"])
    parent = validate_run(parent_dir, spec, config)
    parent_identity = load_json(parent_dir / "provenance.json")["identity"]
    for key in ("source_files", "patch_sha256", "overlay_files", "environment_freeze", "dataset", "model"):
        require(parent_identity[key] == identity[key], "Ablation changes parent execution identity: " + key)
    contract = next(item for item in manifest["ablations"] if item["parent_run_id"] == spec["run_id"] and item["variant"] == args.variant)
    directory = parent_dir / "ablations" / args.variant
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = parent_dir / f"ours_task_{spec['tasks'] - 1}.pth"
    proof = {"ok": False, "contract": contract, "started_at": time.time(), "argv": sys.argv,
             "parent_provenance_sha256": parent["provenance_sha256"], "checkpoint_sha256": sha256(checkpoint),
             "identity": identity, "job_id": os.environ["SLURM_JOB_ID"]}
    try:
        command = [sys.executable, "-m", "ours_sema.reload", "--config", str(parent_dir / "config.json"),
                   "--checkpoint", str(checkpoint), "--variant", args.variant,
                   "--output", str(directory / "evaluation.json"), "--predictions", str(directory / "predictions.npz")]
        proof["process"] = subprocess_record(command, args.source, environment, directory / "evaluation.log")
        require(proof["process"]["returncode"] == 0, "Ablation process failed; see evaluation.log")
        result = load_json(directory / "evaluation.json")
        require(result["variant"] == args.variant and result["reload_exact"] is None, "Invalid ablation mode receipt")
        require(result["evaluation_count"] == parent["reload"]["evaluation_count"], "Ablation lost evaluation examples")
        proof["evaluation_sha256"] = sha256(directory / "evaluation.json")
        proof["predictions_sha256"] = sha256(directory / "predictions.npz")
        proof["ok"] = True
    except BaseException:
        proof["error"] = traceback.format_exc()
        raise
    finally:
        proof["ended_at"] = time.time()
        save_json(directory / "provenance.json", proof)
        refresh(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source", type=Path, required=True, help="Patched exact native tree")
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="Overlay root containing ours_core and ours_sema")
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, action="append", required=True)
    parser.add_argument("--smoke-root", type=Path, help="Defaults to manifest runs_root")
    parser.add_argument("--variant", choices=("oracle", "random", "uniform"))
    args = parser.parse_args()
    for key in ("manifest", "source", "patch", "repo", "work_root"):
        setattr(args, key, getattr(args, key).resolve())
    require(os.environ.get("SLURM_JOB_ID"), "Computation requires sbatch")
    require(os.environ.get("SLURM_JOB_ACCOUNT") == "ys_ms", "Wrong SLURM account")
    require(os.environ.get("SLURM_JOB_PARTITION") == "base_suma_rtx3090", "Wrong GPU partition")
    require(os.environ.get("SLURM_JOB_QOS", "base_qos") == "base_qos", "Wrong GPU QOS")
    require("node05" not in os.environ.get("SLURMD_NODENAME", ""), "Excluded node05 allocated")
    manifest = load_manifest(args.manifest)
    matches = [row for row in manifest["runs"] if row["run_id"] == args.run_id]
    require(len(matches) == 1, "Unknown run ID")
    spec = matches[0]
    config = load_json(args.manifest.parent / spec["config"])
    environment = child_environment(args)
    identity = readiness(args, spec)
    if args.variant:
        run_ablation(args, manifest, spec, config, identity, environment)
        return
    gates = [] if spec["scope"] == "smoke" else smoke_gate(manifest, args.smoke_root or Path(manifest["runs_root"]), identity, args.manifest.parent)
    run_dir = Path(spec["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=False)
    # Use the exact generated bytes, preserving its identity and native settings.
    (run_dir / "config.json").write_bytes((args.manifest.parent / spec["config"]).read_bytes())
    proof = {"ok": False, "run_id": spec["run_id"], "scope": spec["scope"], "argv": sys.argv,
             "started_at": time.time(), "manifest_sha256": sha256(args.manifest),
             "config_sha256": sha256(run_dir / "config.json"), "identity": identity,
             "smoke_gate": gates, "job_id": os.environ["SLURM_JOB_ID"],
             "slurm": {key: value for key, value in os.environ.items() if key.startswith("SLURM_")},
             "offline_environment": {key: environment[key] for key in ("SEMA_DATA_ROOT", "HF_HOME", "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "PYTHONPATH", "PYTHONNOUSERSITE", "LD_LIBRARY_PATH")},
             "checkpoint_evidence": None, "reload_process": None, "reload_sha256": None}
    try:
        command = [sys.executable, str(args.source / "main.py"), "--config", str(run_dir / "config.json")]
        # Native logs use relative paths; isolate every run (and retry) so
        # concurrent SEMA/FT runs cannot race or overwrite earlier native logs.
        proof["training_process"] = subprocess_record(command, run_dir, environment, run_dir / "train.log")
        process = proof["training_process"]
        proof["training_wall_seconds"] = process["ended_at"] - process["started_at"]
        require(process["returncode"] == 0, "Native training failed; see train.log")
        rows = validate_stages(run_dir, spec, config)
        proof["resources"] = resource_summary(rows)
        proof["stage_metrics_sha256"] = sha256(run_dir / "stage_metrics.jsonl")
        if spec["method"] == "ours":
            proof["checkpoint_evidence"] = checkpoint_evidence(run_dir, spec, config, rows)
            checkpoint = run_dir / f"ours_task_{spec['tasks'] - 1}.pth"
            reload_module, extra = "ours_sema.reload", []
        else:
            proof["checkpoint_evidence"] = native_checkpoint_evidence(run_dir, spec, rows)
            checkpoint = run_dir / "native_final.pth"
            reload_module = "ours_sema.native_checkpoint"
            extra = ["--checkpoint-sha256", proof["checkpoint_evidence"]["sha256"]]
        command = [sys.executable, "-m", reload_module, "--config", str(run_dir / "config.json"),
                   "--checkpoint", str(checkpoint), "--expected-stage-metrics", str(run_dir / "stage_metrics.jsonl"),
                   "--output", str(run_dir / "reload.json"), "--predictions", str(run_dir / "reload_predictions.npz"), *extra]
        proof["reload_process"] = subprocess_record(command, run_dir, environment, run_dir / "reload.log")
        require(proof["reload_process"]["returncode"] == 0, "Fresh strict reload failed; see reload.log")
        proof["reload_sha256"] = sha256(run_dir / "reload.json")
        # Independent artifact-level validation uses the same collector contract.
        validate_run(run_dir, spec, config, provenance_required=False)
        artifacts = ["config.json", "train.log", "stage_metrics.jsonl", "reload.json", "reload.log", "reload_predictions.npz"]
        if spec["method"] != "ours":
            artifacts.append("native_checkpoint.json")
        proof["artifacts"] = {name: sha256(run_dir / name) for name in artifacts}
        proof["ok"] = True
    except BaseException:
        proof["error"] = traceback.format_exc()
        raise
    finally:
        proof["ended_at"] = time.time()
        proof["wall_seconds"] = proof["ended_at"] - proof["started_at"]
        save_json(run_dir / "provenance.json", proof)
        refresh(run_dir)
    print(json.dumps({"run_id": spec["run_id"], "ok": proof["ok"], "provenance": str(run_dir / "provenance.json")}))


if __name__ == "__main__":
    main()
