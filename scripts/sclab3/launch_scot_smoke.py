"""Launch public-helper and paper-equation SCoT smokes from an authenticated CPU preparation.

Creates fresh pair/run directories only; never edits the preparation or installs
packages. Launch acknowledgement is not evidence of successful GPU training.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback


ROOT = Path("/home/user/midori")
RUNS = ROOT / "runs"
DATASETS = ROOT / "vqa-paper-data/datasets"
REVISION = "99ced5253f5453906e364fd4b27669b18dea8ea4"
PAYLOAD_MANIFEST_SHA256 = "7bd7ee43da97fe49c40741e5b9821491cc5cfa756e80ef8e6bb792d37ee41a38"
SELECTOR = ROOT / "src/tools/s09r-er-smoke-s5FzFEnV/launch_er_smoke.py"
SELECTOR_SHA256 = "b58ea0ddad7b7f5f21d9b75198907e280545b86f96953b38974ec02bc0726c54"
PAYLOAD_FILES = {"prepare_scot.py", "check_scot.py", "0001-execution.patch",
                 "0002-paper-consolidation.patch"}
TASKS = ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count",
         "q_action", "q_color", "q_type", "q_subcategory", "q_causal"]
LABELS = {"public": "official-public-helper", "paper": "paper-equation-port"}

MEMORY_RUNNER = '''"""Run the native module unchanged, then report worker CUDA allocator peaks."""
import json
from pathlib import Path
import runpy

runpy.run_module("vqacl_tv", run_name="__main__", alter_sys=True)
import torch
assert torch.cuda.is_initialized(), "CUDA was not initialized by the trainer"
torch.cuda.synchronize(0)
report = {"device": 0,
    "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
    "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(0),
    "scope": "training worker PyTorch allocator; excludes non-PyTorch CUDA allocations"}
(Path(__file__).resolve().parent / "cuda-memory.json").write_text(
    json.dumps(report, indent=2) + "\\n")
print("CUDA_MEMORY_PEAK", report, flush=True)
'''

# Separate process: imports, parser seeding and CPU probes cannot perturb either
# training worker's RNG, cuDNN settings, precision, or initialization sequence.
PREFLIGHT = r'''
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
import torch
import transformers
import vqacl_tv
from vqa_model import VLT5VQA
from param import parse_args
from trainer_base import TrainerBase
from Question_type import All_task

a = parse_args()
assert a.seed == 66666 and not a.ifseed
assert (a.epochs, a.train_topk, a.valid_topk) == (1, 160, 100)
assert (a.batch_size, a.valid_batch_size, a.num_workers) == (80, 100, 4)
assert a.optim == "adamw" and a.lr == 1e-4 and a.warmup_ratio == 0.1
assert a.clip_grad_norm == 5 and a.gradient_accumulation_steps == 1
assert a.distributed and a.multiGPU and a.fp16 and a.from_scratch
assert a.memory and a.m_size == 5000 and a.now_train
assert a.comp_cate == "G-1" and a.num_beams == 5
assert a.backbone == "models/t5-base" and a.load is None
assert (a.train, a.valid, a.test) == ("karpathy_train", "karpathy_val", "karpathy_test")
run = Path(a.output).parent
manifest = json.loads((run / "manifest.json").read_text())
expected_runtime = manifest["runtime_versions"]
assert list(sys.version_info[:2]) == expected_runtime["python"]
assert torch.__version__ == expected_runtime["torch"]
assert transformers.__version__ == expected_runtime["transformers"]
assert All_task == manifest["tasks"]
assert Path(sys.prefix).resolve() == Path(manifest["runtime"]).parent.parent.resolve()
a.gpu = 0
base = TrainerBase(a, train=False)
config = base.create_config()
tokenizer = base.create_tokenizer()
text = "what color is the car"
assert tokenizer.decode(tokenizer.encode(text), skip_special_tokens=True).strip() == text
assert config.model_type == "t5" and config.d_model == 768
(run / "preflight-model-config.json").write_text(config.to_json_string())
(run / "parsed-args.json").write_text(json.dumps(vars(a), indent=2, default=str) + "\n")
packages = sorted([dict(name=d.metadata["Name"], version=d.version,
    direct_url=d.read_text("direct_url.json")) for d in metadata.distributions()],
    key=lambda d: d["name"].lower())
(run / "runtime-packages.json").write_text(json.dumps(packages, indent=2) + "\n")
assert not torch.cuda.is_initialized(), "CPU preflight initialized CUDA"
print("SCOT_NATIVE_CPU_PREFLIGHT_PASS", flush=True)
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


def save_json(path, value):
    # Atomic replacements keep partial launches readable by the status helper.
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(str(temporary), str(path))


def clean_environment():
    environment = dict(os.environ)
    for key in list(environment):
        if key.startswith(("PYTHON", "GIT_", "TORCH", "NCCL_", "CUBLAS_")) or key in (
                "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
                "MASTER_PORT", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
            environment.pop(key)
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
        TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:32,garbage_collection_threshold:0.8")
    return environment


def validate_preparation(preparation, environment):
    record = json.loads((preparation / "manifest.json").read_text())
    require(record.get("kind") == "SCoT-public-and-paper-CPU-preparation"
            and record.get("stage") == "complete" and record.get("cpu_gate_pass") is True
            and record.get("gpu_training") is False, "Preparation has not passed both CPU gates")
    require(Path(record["prepare_dir"]).resolve() == preparation, "Preparation path mismatch")
    require(record["source"]["revision"] == REVISION, "Pinned revision mismatch")
    payload = preparation / "payload"
    require({p.name for p in payload.iterdir()} == PAYLOAD_FILES | {"SHA256SUMS"},
            "Unexpected frozen payload contents")
    sums = payload / "SHA256SUMS"
    require(sums.is_file() and not sums.is_symlink()
            and digest_file(sums) == PAYLOAD_MANIFEST_SHA256, "Untrusted payload SHA256SUMS")
    hashes = {"SHA256SUMS": PAYLOAD_MANIFEST_SHA256}
    for line in sums.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *]([^/\\]+)", line)
        require(match is not None, "Malformed frozen payload checksum")
        checksum, name = match.groups()
        require(name in PAYLOAD_FILES and name not in hashes, "Unexpected payload entry")
        file = payload / name
        require(file.is_file() and not file.is_symlink() and digest_file(file) == checksum,
                "Frozen payload changed: " + name)
        hashes[name] = checksum
    require(set(hashes) == PAYLOAD_FILES | {"SHA256SUMS"}
            and hashes == record["payload_sha256"], "Incomplete payload identity")
    for variant in LABELS:
        patches = ["0001-execution.patch"] + (["0002-paper-consolidation.patch"] if variant == "paper" else [])
        item = record["variants"][variant]
        require(item.get("cpu_gate_pass") is True and item["label"] == LABELS[variant]
                and item["patches"] == patches
                and item["patch_sha256"] == {name: hashes[name] for name in patches},
                "Variant preparation mismatch: " + variant)
    source = ROOT / "src/SCoT-99ced52"
    require(Path(record["source"]["path"]).resolve() == source.resolve(), "Unexpected pinned checkout")
    archive = preparation / "source.tar"
    require(archive.is_file() and not archive.is_symlink(), "Missing regular source archive")
    archive_hash = digest_file(archive)
    require(archive_hash == record["source_archive_sha256"], "Frozen source archive changed")
    # Authenticate archive bytes against the pinned Git object, not an editable
    # prepared tree or an editable manifest's self-reported archive hash.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(["git", "-C", str(source), "archive", "--format=tar", REVISION],
            stdout=subprocess.PIPE, stderr=errors, env=environment)
        digest = hashlib.sha256()
        with process.stdout:
            for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
                digest.update(block)
        rc = process.wait()
        errors.seek(0)
        require(rc == 0, "Cannot authenticate pinned archive: " + errors.read().decode(errors="replace"))
    require(digest.hexdigest() == archive_hash, "Source archive differs from pinned revision")
    model = preparation / "shared/models/t5-base"
    require(Path(record["model"]["path"]).resolve() == model.resolve() and model.is_dir()
            and not model.is_symlink(), "Unexpected shared model directory")
    model_hashes = {}
    for path in sorted(model.rglob("*")):
        require(not path.is_symlink(), "Shared model contains symlink: " + str(path))
        if path.is_file():
            model_hashes[str(path.relative_to(model))] = digest_file(path)
    require(model_hashes == record["model"]["files_sha256"] and model_hashes,
            "Shared model files changed")
    require(DATASETS.is_dir() and Path(record["datasets"]).resolve() == DATASETS.resolve(),
            "Approved dataset path mismatch")
    required_files = ["QuesId_task_map.json", "ImgId_cate_map.json",
        "vqa/trainval_ans2label.json", "vqa/trainval_label2ans.json",
        "vqa/v2_mscoco_train2014_annotations.json", "vqa/v2_mscoco_val2014_annotations.json",
        "COCO/features/train2014_obj36.h5", "COCO/features/val2014_obj36.h5"]
    for split in ("karpathy_train", "karpathy_val", "karpathy_test"):
        required_files.append("vqa/" + split + ".json")
        required_files.extend("vqa/Partition_Q/" + split + "_" + task + ".json" for task in TASKS)
    for name in required_files:
        path = DATASETS / name
        require(path.is_file() and path.stat().st_size > 0 and os.access(str(path), os.R_OK),
                "Required dataset asset is missing, empty, or unreadable: " + str(path))
    runtime = Path(record["runtime"]["executable"])
    require(runtime.is_absolute() and runtime.is_file(), "Prepared native runtime is missing")
    require(record["runtime"]["python"] == [3, 10]
            and record["runtime"]["torch"] == "2.2.2+cu121"
            and record["runtime"]["transformers"] == "4.30.2", "Unexpected prepared runtime")
    return record, model, runtime


def load_selector():
    require(SELECTOR.is_file() and digest_file(SELECTOR) == SELECTOR_SHA256,
            "Verified GPU selector is missing or changed")
    spec = importlib.util.spec_from_file_location("verified_er_gpu_selector", str(SELECTOR))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_gpu


def gpu_inventory():
    gpu = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    return gpu, apps


def select_pair(selector, inventory):
    gpu, apps = inventory
    first = selector(gpu, apps)
    if first is None:
        raise SystemExit(2)
    second = selector(gpu, apps + "\n" + first[1] + "\n")
    if second is None:
        raise SystemExit(2)
    return first, second


def extract_source(archive_path, code):
    code.mkdir()
    with tarfile.open(str(archive_path), "r:") as archive:
        members = archive.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts
                    and (member.isfile() or member.isdir()), "Unsafe source archive member")
        archive.extractall(str(code), members=members)


def smoke_flags(run):
    return ["--distributed", "--multiGPU", "--train", "karpathy_train",
        "--valid", "karpathy_val", "--test", "karpathy_test", "--optim", "adamw",
        "--warmup_ratio", "0.1", "--clip_grad_norm", "5", "--lr", "1e-4",
        "--epochs", "1", "--num_workers", "4", "--backbone", "models/t5-base",
        "--output", str(run / "snap"), "--num_beams", "5", "--batch_size", "80",
        "--valid_batch_size", "100", "--from_scratch", "--comp_cate", "G-1",
        "--now_train", "--gradient_accumulation_steps", "1", "--fp16", "--memory",
        "--m_size", "5000", "--train_topk", "160", "--valid_topk", "100"]


def available_ports():
    sockets = []
    try:
        for _ in LABELS:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(sock)
            sock.bind(("0.0.0.0", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def check_port(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", port))


def run_logged(argv, run, environment, name):
    with (run / (name + ".stdout.log")).open("xb") as stdout, \
            (run / (name + ".stderr.log")).open("xb") as stderr:
        subprocess.run(argv, cwd=str(run / "code"), env=environment,
                       stdout=stdout, stderr=stderr, check=True)


def prepare_run(run, variant, preparation, prepared, model, runtime, gpu, port, base_env):
    run.mkdir()
    (run / "snap").mkdir()
    shutil.copyfile(preparation / "source.tar", run / "source.tar")
    shutil.copyfile(Path(__file__), run / "launch_scot_smoke.py")
    code = run / "code"
    extract_source(run / "source.tar", code)
    patches = prepared["variants"][variant]["patches"]
    for name in patches:
        shutil.copyfile(preparation / "payload" / name, run / name)
        run_logged(["git", "apply", "--check", str(run / name)], run, base_env, name + ".check")
        run_logged(["git", "apply", str(run / name)], run, base_env, name + ".apply")
    source_hashes = {str(path.relative_to(code)): digest_file(path)
                     for path in sorted(code.rglob("*")) if path.is_file()}
    (code / "models").mkdir(exist_ok=True)
    (code / "models/t5-base").symlink_to(model, target_is_directory=True)
    (code / "datasets").symlink_to(DATASETS, target_is_directory=True)
    environment = dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu[0]),
        PYTHONPATH=str(code) + os.pathsep + str(code / "VL-T5/src"),
        HF_HOME=str(run / "runtime-cache"), TRANSFORMERS_CACHE=str(run / "runtime-cache/transformers"),
        WANDB_DIR=str(run), MPLCONFIGDIR=str(run / "runtime-cache/matplotlib"),
        XDG_CACHE_HOME=str(run / "runtime-cache/xdg"))
    flags = smoke_flags(run)
    prefix = [str(runtime), "-m", "torch.distributed.run", "--nproc_per_node=1",
              "--master_addr=127.0.0.1", "--master_port=" + str(port)]
    native_argv = prefix + ["-m", "vqacl_tv"] + flags
    runner = run / "measure_cuda_memory.py"
    runner.write_text(MEMORY_RUNNER)
    argv = prefix + [str(runner)] + flags
    recorded_keys = ("PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONPATH",
        "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY", "WANDB_MODE", "TOKENIZERS_PARALLELISM",
        "PYTORCH_CUDA_ALLOC_CONF", "CUDA_VISIBLE_DEVICES", "HF_HOME",
        "TRANSFORMERS_CACHE", "WANDB_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME",
        "PATH", "LD_LIBRARY_PATH")
    overrides = {key: environment[key] for key in recorded_keys if key in environment}
    removed = sorted(set(os.environ) - set(environment))
    manifest = dict(kind="SCoT-smoke", label=LABELS[variant], variant=variant,
        preparation=str(preparation), revision=REVISION, runtime=str(runtime), tasks=TASKS,
        runtime_versions={key: prepared["runtime"][key] for key in ("python", "torch", "transformers")},
        argv=argv, native_train_argv=native_argv, cwd=str(code), environment=overrides,
        environment_overrides=overrides, environment_unset=removed,
        datasets=str(DATASETS.resolve()), model=prepared["model"],
        payload_sha256=prepared["payload_sha256"], source_archive_sha256=prepared["source_archive_sha256"],
        patch_sha256=prepared["variants"][variant]["patch_sha256"], source_files_sha256=source_hashes,
        launcher_sha256=digest_file(run / "launch_scot_smoke.py"),
        memory_runner_sha256=digest_file(runner), gpu_index=gpu[0], gpu_uuid=gpu[1], port=port,
        seed="native parse_args default 66666; no extra seed flags",
        smoke_overrides=dict(epochs=1, train_topk=160, valid_topk=100),
        memory_measurement="cuda-memory.json: worker PyTorch allocator peaks, not total NVML VRAM")
    save_json(run / "manifest.json", manifest)
    (run / "gpu.txt").write_text("index={}\nuuid={}\n".format(*gpu))
    cpu_environment = dict(environment, CUDA_VISIBLE_DEVICES="")
    run_logged([str(runtime), "-c", PREFLIGHT] + flags, run, cpu_environment, "native-preflight")
    command = "#!/usr/bin/env bash\nset -euo pipefail\nRUN=" + shlex.quote(str(run)) + "\n"
    command += "trap 'rc=$?; printf \"%s\\n\" \"$rc\" > \"$RUN/exit_code\"; date -Is > \"$RUN/finished_at\"' EXIT\n"
    command += "date -Is > \"$RUN/started_at\"\ncd " + shlex.quote(str(code)) + "\n"
    for key in removed:
        command += "unset " + shlex.quote(key) + "\n"
    for key, value in overrides.items():
        command += "export " + key + "=" + shlex.quote(value) + "\n"
    command += " ".join(shlex.quote(value) for value in argv) + "\n"
    (run / "cmd.sh").write_text(command)
    return environment


def launch(preparation):
    require(RUNS.is_dir() and RUNS.resolve() == Path("/data/midori/runs"),
            "Runs must resolve to /data/midori/runs; refuse root-disk checkpoints")
    require(os.access(str(RUNS), os.W_OK), "Run directory is not writable")
    environment = clean_environment()
    prepared, model, runtime = validate_preparation(preparation, environment)
    selector = load_selector()
    initial_inventory = gpu_inventory()
    try:
        selected = select_pair(selector, initial_inventory)
    except SystemExit:
        print("NO_FREE_GPU_PAIR", file=sys.stderr, flush=True)
        raise
    weights = sum(path.stat().st_size for path in model.rglob("*")
                  if path.is_file() and path.suffix in (".bin", ".safetensors"))
    require(weights > 0, "No exported model weights")
    # Each variant writes 10 LAST + 9 ft + initial + final = 21 full states.
    # Budget 22 per variant, 2x backbone bytes for multimodal state/serialization,
    # plus shared log/source headroom. Never reuse QUAD's ten-checkpoint budget.
    required = 2 * 22 * (2 * weights) + 4 * 1024**3
    free = shutil.disk_usage(RUNS).free
    require(free >= required, "Insufficient disk: free={} required={}".format(free, required))
    pair = Path(tempfile.mkdtemp(prefix="scot-dual-smoke-" + datetime.now().strftime("%Y%m%d-%H%M%S-"),
                                 dir=str(RUNS)))
    ports = available_ports()
    record = dict(kind="SCoT-dual-smoke", preparation=str(preparation), runtime=str(runtime), tasks=TASKS,
        started_at=datetime.now(timezone.utc).isoformat(), state="preparing", variants={},
        disk_budget=dict(free_bytes=free, required_bytes=required, checkpoints_per_variant=22,
                         checkpoint_budget_bytes=2 * weights),
        preparation_manifest_sha256=digest_file(preparation / "manifest.json"),
        payload_manifest_sha256=PAYLOAD_MANIFEST_SHA256)
    for variant, gpu in zip(LABELS, selected):
        record["variants"][variant] = dict(run=str(pair / variant), gpu_index=gpu[0],
                                           gpu_uuid=gpu[1], state="preparing")
    save_json(pair / "pair.json", record)
    save_json(pair / "initial-gpu-inventory.json", dict(zip(("gpu_csv", "app_csv"), initial_inventory)))
    processes = []
    try:
        environments = {}
        for (variant, gpu), port in zip(zip(LABELS, selected), ports):
            environments[variant] = prepare_run(pair / variant, variant, preparation, prepared,
                                               model, runtime, gpu, port, environment)
            record["variants"][variant]["state"] = "prepared"
            save_json(pair / "pair.json", record)
        require(shutil.disk_usage(RUNS).free >= required, "Disk budget no longer available after preflight")
        inventory = gpu_inventory()
        save_json(pair / "prelaunch-gpu-inventory.json", dict(zip(("gpu_csv", "app_csv"), inventory)))
        # No reservation is assumed: a changed selection aborts rather than
        # silently relocating either already-preflighted command.
        require(select_pair(selector, inventory) == selected, "Free GPU pair changed during CPU preflight")
        for port in ports:
            check_port(port)
        record["state"] = "launching"
        save_json(pair / "pair.json", record)
        for (variant, gpu), port in zip(zip(LABELS, selected), ports):
            for previous, process in processes:
                require(process.poll() is None and not (pair / previous / "exit_code").exists(),
                        "Prior launch already exited; refusing another launch")
            run = pair / variant
            # Re-observe this GPU immediately before every spawn. The first
            # worker may now own its GPU; only the pending device must be free.
            gpu_csv, app_csv = gpu_inventory()
            row = "\n".join(line for line in gpu_csv.splitlines()
                            if int(line.split(",")[0].strip()) == gpu[0])
            if selector(row, app_csv) != gpu:
                print("NO_FREE_GPU: pending device became occupied", file=sys.stderr, flush=True)
                raise SystemExit(2)
            save_json(run / "launch-gpu-inventory.json", dict(gpu_csv=gpu_csv, app_csv=app_csv))
            check_port(port)
            record["variants"][variant]["state"] = "launching"
            save_json(pair / "pair.json", record)
            for previous, process in processes:
                require(process.poll() is None and not (pair / previous / "exit_code").exists(),
                        "Prior launch exited before the next spawn")
            with (run / "run.log").open("xb") as stream:
                process = subprocess.Popen(["setsid", "nohup", "bash", str(run / "cmd.sh")],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=str(run), env=environments[variant])
            processes.append((variant, process))
            record["variants"][variant].update(pid=process.pid, state="launched")
            save_json(pair / "pair.json", record)
            (run / "pid").write_text(str(process.pid) + "\n")
            deadline = time.monotonic() + 10
            while not (run / "started_at").exists():
                require(process.poll() is None, "Launch shell exited before acknowledgement")
                require(time.monotonic() < deadline, "Launch shell did not acknowledge startup")
                time.sleep(0.05)
            require(process.poll() is None and not (run / "exit_code").exists(),
                    "Launch exited during shell acknowledgement")
        record["state"] = "launched"
        save_json(pair / "pair.json", record)
    except BaseException as error:
        record.update(state="launch_failed", error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), failed_at=datetime.now(timezone.utc).isoformat())
        for item in record["variants"].values():
            if item["state"] != "launched":
                item["state"] = "not_launched"
        save_json(pair / "pair.json", record)
        print("PAIR_FAILED: " + str(pair), file=sys.stderr, flush=True)
        raise
    print("PAIR:", pair, flush=True)
    for variant in LABELS:
        item = record["variants"][variant]
        print("{} RUN={} PID={} GPU={} UUID={}".format(variant.upper(), item["run"],
            item["pid"], item["gpu_index"], item["gpu_uuid"]), flush=True)
    print("Launch acknowledgement only; GPU execution and smoke success are not yet verified.", flush=True)
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", required=True, type=Path,
                        help="CPU-pass S13c preparation directory (preserved unchanged)")
    arguments = parser.parse_args()
    sys.dont_write_bytecode = True
    launch(arguments.prepare.resolve())


if __name__ == "__main__":
    main()
