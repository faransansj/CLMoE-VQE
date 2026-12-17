"""Prepare isolated public/paper SCoT trees on SCLAB3; never launch GPU work.

The handoff must independently authenticate SHA256SUMS before invoking this
script. Its entries cover every payload file except the manifest itself.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import traceback


REVISION = "99ced5253f5453906e364fd4b27669b18dea8ea4"
ROOT = Path("/home/user/midori")
SOURCE = ROOT / "src/SCoT-99ced52"
RUNS = ROOT / "runs"
ENVIRONMENT = Path("/data/midori/envs/quad-py38")
CACHE = Path("/data/midori/hf_cache/transformers")
DATASETS = ROOT / "vqa-paper-data/datasets"
PAYLOAD_FILES = {
    "0001-execution.patch", "0002-paper-consolidation.patch",
    "check_scot.py", "prepare_scot.py",
}

# Loading is explicitly offline and CPU-only. Only the new destination is saved.
EXPORT_MODEL = r'''
import json
from pathlib import Path
import sys
import torch
import transformers
from transformers import T5ForConditionalGeneration, T5Tokenizer

if transformers.__version__ != "4.2.1":
    raise RuntimeError("Expected transformers 4.2.1")
if torch.__version__ != "2.0.1+cu118":
    raise RuntimeError("Expected torch 2.0.1+cu118")
cache, destination = map(Path, sys.argv[1:])
if destination.exists() or destination.is_symlink():
    raise RuntimeError("Model destination already exists")
model = T5ForConditionalGeneration.from_pretrained(
    "t5-base", cache_dir=str(cache), local_files_only=True)
tokenizer = T5Tokenizer.from_pretrained(
    "t5-base", cache_dir=str(cache), local_files_only=True)
if model.config.model_type != "t5" or model.config.d_model != 768:
    raise RuntimeError("Cached model is not t5-base")
if any(parameter.device.type != "cpu" for parameter in model.parameters()):
    raise RuntimeError("Model export must remain CPU-only")
destination.mkdir()
model.save_pretrained(str(destination))
tokenizer.save_pretrained(str(destination))
if torch.cuda.is_initialized():
    raise RuntimeError("CUDA initialized during model export")
print(json.dumps({"model": "t5-base", "cache": str(cache),
    "destination": str(destination), "torch": torch.__version__,
    "transformers": transformers.__version__, "cuda_initialized": False}))
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_payload(payload):
    """Return authenticated-in-handoff payload bytes and their checked hashes."""
    require(payload.is_dir(), "Payload directory missing: " + str(payload))
    require({path.name for path in payload.iterdir()} == PAYLOAD_FILES | {"SHA256SUMS"},
            "Payload must contain exactly four named files and SHA256SUMS")
    for name in PAYLOAD_FILES | {"SHA256SUMS"}:
        path = payload / name
        require(path.is_file() and not path.is_symlink(), "Non-regular payload file: " + name)
    contents = {name: (payload / name).read_bytes() for name in PAYLOAD_FILES | {"SHA256SUMS"}}
    entries = {}
    for line in contents["SHA256SUMS"].decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *]([^/\\]+)", line)
        require(match is not None, "Malformed SHA256SUMS line")
        checksum, name = match.groups()
        require(name in PAYLOAD_FILES and name not in entries,
                "Unknown or duplicate checksum entry: " + name)
        entries[name] = checksum.lower()
    require(set(entries) == PAYLOAD_FILES, "Incomplete SHA256SUMS coverage")
    for name, checksum in entries.items():
        require(hashlib.sha256(contents[name]).hexdigest() == checksum,
                "Payload checksum mismatch: " + name)
    entries["SHA256SUMS"] = hashlib.sha256(contents["SHA256SUMS"]).hexdigest()
    return contents, entries


def cpu_environment():
    environment = dict(os.environ)
    # Do not inherit another checkout, interpreter path, or GPU selection.
    for name in ("PYTHONPATH", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        environment.pop(name, None)
    environment.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1", HF_HOME=str(CACHE.parent),
        TRANSFORMERS_CACHE=str(CACHE), WANDB_MODE="disabled", GIT_OPTIONAL_LOCKS="0")
    return environment


def validate_server():
    require(socket.gethostname() == "user-G5500-V7", "Wrong hostname; expected SCLAB3")
    require(Path.home() == Path("/home/user"), "Wrong home; expected /home/user")
    require(sys.version_info[:2] == (3, 8), "Use the native Python 3.8 environment")
    require(Path(sys.prefix).resolve() == ENVIRONMENT,
            "Use /data/midori/envs/quad-py38/bin/python")
    require(RUNS.is_dir() and RUNS.resolve() == Path("/data/midori/runs"),
            "Run directory must resolve to /data/midori/runs")
    require(os.access(str(RUNS), os.W_OK), "Run directory is not writable")
    free = shutil.disk_usage(RUNS).free
    require(free >= 4 * 1024**3, "Need at least 4 GiB free for CPU preparation")
    return free


def source_identity(source, environment):
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(source)] + list(arguments),
                                       env=environment, text=True).strip()
    require(source.is_dir(), "Pinned source directory missing")
    require(Path(git("rev-parse", "--show-toplevel")).resolve() == source.resolve(),
            "Source path is not the checkout root")
    require(git("rev-parse", "HEAD") == REVISION, "Unexpected SCoT revision")
    require(not git("status", "--porcelain", "--untracked-files=no"),
            "Pinned source has tracked modifications; it must remain untouched")
    return {"path": str(source), "revision": REVISION, "tracked_clean": True}


def scot_runtime(environment, run):
    """Reuse the inventoried SCoT venv without installing or modifying packages."""
    candidates = set()
    for depth in range(4):
        candidates.update(ROOT.glob("*/" * depth + ".venv-scot/bin/python"))
    alternate = Path("/data/midori/envs/scot-py310/bin/python")
    if alternate.is_file():
        candidates.add(alternate)
    candidates = sorted(path for path in candidates if path.is_file())
    require(len(candidates) == 1,
            "Expected one existing SCoT runtime; found: " + repr([str(p) for p in candidates]))
    runtime = candidates[0]
    probe = (
        "import json,sys,torch,transformers; "
        "print(json.dumps(dict(python=list(sys.version_info[:2]),prefix=sys.prefix,"
        "torch=torch.__version__,transformers=transformers.__version__)))"
    )
    run_logged([str(runtime), "-c", probe], run, environment,
               run / "runtime-version.json", run / "runtime-version.stderr.log")
    version = json.loads((run / "runtime-version.json").read_text())
    require(version["python"] == [3, 10], "Expected SCoT Python 3.10")
    require(version["torch"] == "2.2.2+cu121", "Expected inventoried torch 2.2.2+cu121")
    require(version["transformers"] == "4.30.2", "Expected transformers 4.30.2")
    require(Path(version["prefix"]).resolve() == runtime.parent.parent.resolve(),
            "SCoT runtime prefix does not match the discovered virtual environment")
    return runtime, version


def extract_source(archive_path, code):
    """Extract the pinned source only; reject links and non-source special files."""
    code.mkdir()
    with tarfile.open(str(archive_path), "r:") as archive:
        members = archive.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts,
                    "Unsafe source archive path: " + member.name)
            require(member.isfile() or member.isdir(),
                    "Source archive contains a link or special file: " + member.name)
        archive.extractall(str(code), members=members)


def run_logged(argv, directory, environment, stdout_path, stderr_path):
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        subprocess.run(argv, cwd=str(directory), env=environment,
                       stdout=stdout, stderr=stderr, check=True)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def prepare(payload):
    free = validate_server()
    environment = cpu_environment()
    run = Path(tempfile.mkdtemp(prefix="s13c-scot-prepare-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=str(RUNS)))
    print("PREPARE_STARTED:", run, flush=True)
    record = {"kind": "SCoT-public-and-paper-CPU-preparation", "gpu_training": False,
        "started_at": datetime.now(timezone.utc).isoformat(), "prepare_dir": str(run),
        "hostname": socket.gethostname(), "python": sys.executable,
        "free_bytes_before": free, "variants": {}, "stage": "verify-payload"}
    try:
        require(run.resolve().parent == Path("/data/midori/runs"), "Unsafe preparation path")
        contents, hashes = verify_payload(payload)
        require(Path(__file__).read_bytes() == contents["prepare_scot.py"],
                "Running preparation script differs from authenticated payload")
        frozen_payload = run / "payload"
        frozen_payload.mkdir()
        for name, content in contents.items():
            with (frozen_payload / name).open("xb") as stream:
                stream.write(content)
        record["payload_sha256"] = hashes
        record["manifest_trust"] = "SHA256SUMS must be anchored by the external handoff"
        record["stage"] = "validate-source-and-assets"
        record["source"] = source_identity(SOURCE, environment)
        require(DATASETS.is_dir(), "Approved shared dataset directory missing")
        require(CACHE.is_dir(), "Validated offline Transformers cache missing")
        record["datasets"] = str(DATASETS.resolve())
        record["model_cache"] = str(CACHE)
        run_logged([sys.executable, "-m", "pip", "freeze"], run, environment,
                   run / "pip-freeze.txt", run / "pip-freeze.stderr.log")
        runtime_environment = dict(environment,
            HF_HOME=str(run / "runtime-cache"),
            TRANSFORMERS_CACHE=str(run / "runtime-cache/transformers"),
            TOKENIZERS_PARALLELISM="false")
        record["stage"] = "check-existing-scot-runtime"
        runtime, version = scot_runtime(runtime_environment, run)
        record["runtime"] = dict(version, executable=str(runtime))
        record["export_environment"] = str(ENVIRONMENT)
        packages = (
            "import json,importlib.metadata as m; "
            "print(json.dumps(sorted([dict(name=d.metadata['Name'],version=d.version,"
            "direct_url=d.read_text('direct_url.json')) for d in m.distributions()],"
            "key=lambda d:d['name'].lower()),indent=2))"
        )
        run_logged([str(runtime), "-c", packages], run, runtime_environment,
                   run / "runtime-packages.json", run / "runtime-packages.stderr.log")
        archive = run / "source.tar"
        record["stage"] = "archive-pinned-source"
        run_logged(["git", "-C", str(SOURCE), "archive", "--format=tar", REVISION],
                   run, environment, archive, run / "git-archive.stderr.log")
        record["source_archive_sha256"] = digest_file(archive)
        for variant in ("public", "paper"):
            record["stage"] = "patch-" + variant
            variant_dir = run / variant
            variant_dir.mkdir()
            code = variant_dir / "code"
            extract_source(archive, code)
            patches = ["0001-execution.patch"]
            if variant == "paper":
                patches.append("0002-paper-consolidation.patch")
            record["variants"][variant] = {"code": str(code), "patches": patches,
                "patch_sha256": {name: hashes[name] for name in patches},
                "label": "official-public-helper" if variant == "public" else "paper-equation-port"}
            for name in patches:
                command = ["git", "apply"]
                patch = str(frozen_payload / name)
                run_logged(command + ["--check", patch], code, environment,
                           variant_dir / (name + ".check.stdout.log"),
                           variant_dir / (name + ".check.stderr.log"))
                run_logged(command + [patch], code, environment,
                           variant_dir / (name + ".apply.stdout.log"),
                           variant_dir / (name + ".apply.stderr.log"))
        record["stage"] = "export-cached-t5-base"
        shared_models = run / "shared/models"
        shared_models.mkdir(parents=True)
        model = shared_models / "t5-base"
        run_logged([sys.executable, "-c", EXPORT_MODEL, str(CACHE), str(model)],
                   run, environment, run / "model-export.stdout.log", run / "model-export.stderr.log")
        record["model"] = {"path": str(model), "source": "offline cached t5-base",
                           "files_sha256": {str(path.relative_to(model)): digest_file(path)
                                            for path in sorted(model.rglob("*")) if path.is_file()}}
        for variant in ("public", "paper"):
            record["stage"] = "cpu-gate-" + variant
            variant_dir = run / variant
            code = variant_dir / "code"
            models = code / "models"
            require(not models.is_symlink(), "Archived models directory must not be a symlink")
            models.mkdir(exist_ok=True)
            (models / "t5-base").symlink_to(model, target_is_directory=True)
            (code / "datasets").symlink_to(DATASETS, target_is_directory=True)
            gate_environment = dict(runtime_environment, PYTHONPATH=os.pathsep.join(
                (str(code), str(code / "VL-T5/src"))))
            command = [str(runtime), str(frozen_payload / "check_scot.py"),
                       "--code", str(code), "--variant", variant]
            record["variants"][variant].update(cpu_gate_argv=command,
                cpu_gate_stdout=str(variant_dir / "cpu-gate.stdout.log"),
                cpu_gate_stderr=str(variant_dir / "cpu-gate.stderr.log"))
            run_logged(command, code, gate_environment,
                       variant_dir / "cpu-gate.stdout.log", variant_dir / "cpu-gate.stderr.log")
            record["variants"][variant]["cpu_gate_pass"] = True
        record.update(stage="complete", cpu_gate_pass=True,
                      finished_at=datetime.now(timezone.utc).isoformat())
        save_json(run / "manifest.json", record)
        print("PREPARE_DIR:", run, flush=True)
        print("PUBLIC_CODE:", run / "public/code", flush=True)
        print("PAPER_CODE:", run / "paper/code", flush=True)
        print("CPU_GATE_PASS: public paper", flush=True)
        print("CPU preparation only; no GPU smoke or training was launched.", flush=True)
        return run
    except BaseException as error:
        record.update(failed_at=datetime.now(timezone.utc).isoformat(),
                      error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc())
        if isinstance(error, subprocess.CalledProcessError):
            record.update(failed_command=error.cmd, exit_code=error.returncode)
        save_json(run / "failure.json", record)
        print("PREPARE_FAILED:", run / "failure.json", file=sys.stderr, flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path,
                        help="Directory whose SHA256SUMS was authenticated by the handoff")
    arguments = parser.parse_args()
    sys.dont_write_bytecode = True
    prepare(arguments.payload.resolve())


if __name__ == "__main__":
    main()
