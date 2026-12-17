"""S09: freeze approved QUAD sources and launch the native ER smoke on SCLAB3."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime

REVISION = "14b1feb21bf57342bcde17b13bedd8d76465e21d"
PATCH_SHA256 = "2346f2b81cae346bc05a2c46e98c3f8b09810c999a1cce2b50d6d8d451c304bb"
DIFF_ARGS = ["diff", "--no-ext-diff", "--no-textconv", "--no-color",
             "--src-prefix=a/", "--dst-prefix=b/", "--full-index", "--binary", "HEAD"]


def select_gpu(gpu_csv, app_csv):
    busy = {line.split(",")[0].strip() for line in app_csv.splitlines() if line.strip()}
    eligible = []
    for line in gpu_csv.splitlines():
        index, uuid, name, used, total, utilization = [part.strip() for part in line.split(",")]
        if uuid not in busy and int(used) < 1024:
            eligible.append((int(index), uuid))
    return min(eligible) if eligible else None


def main():
    root = Path.home() / "midori"
    repo = root / "src/QUAD-14b1feb"
    datasets = root / "vqa-paper-data/datasets"
    python = Path("/data/midori/envs/quad-py38/bin/python")
    runs = root / "runs"
    if runs.resolve() != Path("/data/midori/runs"):
        raise SystemExit("RUNS_PATH_MISMATCH: refuse root-disk checkpoints")
    if not python.is_file() or not datasets.is_dir():
        raise SystemExit("MISSING_ENV_OR_DATA")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise SystemExit("REVISION_MISMATCH")
    patch = subprocess.check_output(["git", "-C", str(repo)] + DIFF_ARGS)
    if hashlib.sha256(patch).hexdigest() != PATCH_SHA256:
        raise SystemExit("SOURCE_PATCH_MISMATCH: preserve source and report")

    gpu_csv = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    app_csv = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    print("== GPU inventory\n" + gpu_csv, flush=True)
    print("== Compute applications\n" + app_csv, flush=True)
    selected = select_gpu(gpu_csv, app_csv)
    if selected is None:
        print("NO_FREE_GPU", flush=True)
        raise SystemExit(2)
    index, uuid = selected
    run = runs / ("er-smoke-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(exist_ok=False)
    print("RUN:", run, flush=True)
    code = run / "code"
    code.mkdir()
    (run / "source.patch").write_bytes(patch)
    with (run / "source.tar").open("xb") as stream:
        subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", REVISION],
                       stdout=stream, check=True)
    subprocess.run(["tar", "-xf", str(run / "source.tar"), "-C", str(code)], check=True)
    subprocess.run(["git", "apply", str(run / "source.patch")], cwd=str(code), check=True)
    (code / "datasets").symlink_to(datasets, target_is_directory=True)
    (run / "gpu.txt").write_text("index={}\nuuid={}\n".format(index, uuid))
    (run / "gpu-inventory.txt").write_text(gpu_csv + "\nCOMPUTE_APPS\n" + app_csv)

    env = dict(os.environ)
    overrides = {
        "CUDA_VISIBLE_DEVICES": str(index),
        "PYTHONPATH": str(code) + ":" + str(code / "VL-T5/src"),
        "QUAD_DATASETS": str(datasets),
        "HF_HOME": "/data/midori/hf_cache",
        "TRANSFORMERS_CACHE": "/data/midori/hf_cache/transformers",
        "WANDB_MODE": "offline", "WANDB_DIR": str(run),
        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1",
    }
    env.update(overrides)
    cwd = code / "VL-T5"
    preflight = (
        "import torch, transformers; import models.ce_buffer; "
        "from tokenization import VLT5TokenizerFast; "
        "tokenizer = VLT5TokenizerFast.from_pretrained('t5-base', local_files_only=True); "
        "text = 'what color is the car'; "
        "assert tokenizer.decode(tokenizer.encode(text), skip_special_tokens=True).strip() == text; "
        "print('ER_IMPORT_TOKENIZER_OK', torch.__version__, transformers.__version__, flush=True)"
    )
    subprocess.run([str(python), "-c", preflight, "--model_name", "buffer_ce_t5"],
                   cwd=str(cwd), env=env, check=True)
    with (run / "pip-freeze.txt").open("x") as stream:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=stream, check=True)

    args = [str(python), "-m", "torch.distributed.launch", "--nproc_per_node=1",
            "--master_port=" + str(29500 + index), "src/models/ce_buffer.py",
            "--distributed", "--multiGPU", "--model_name", "buffer_ce_t5", "--proto_type", "both",
            "--train", "karpathy_train", "--valid", "karpathy_val", "--test", "karpathy_test",
            "--optim", "adamw", "--warmup_ratio", "0.1", "--clip_grad_norm", "5",
            "--lr", "1e-4", "--epochs", "1", "--num_workers", "4",
            "--backbone", "t5-base", "--output", str(run / "snap"), "--num_beams", "5",
            "--batch_size", "80", "--valid_batch_size", "100", "--from_scratch",
            "--memory", "--m_size", "5000", "--comp_cate", "G-1", "--now_train",
            "--train_topk", "160", "--valid_topk", "100",
            "--experiment_name", run.name, "--exp_grp", "ER_SMOKE_PUBLIC_CODE"]
    manifest = {"kind": "smoke-only", "revision": revision, "source_patch_sha256": PATCH_SHA256,
                "argv": args, "environment": overrides, "gpu_index": index, "gpu_uuid": uuid,
                "seed_default": 66666, "ifseed": False, "prototype_mode": "both (no prototype concatenation)",
                "scorer": "VQAEvaluator.evaluate_raw annotator consensus",
                "decoding": "num_beams flag=5 is not forwarded by ce_buffer.predict; model config defaults apply",
                "vision_projector": "Public config defaults to linear unless mm_projector_type is present",
                "protocol_difference": "recognition val eligible=5570; paper=5579",
                "training_cap": "160 per visual-group dataset, including replay loader",
                "test_cap": "100 per task, all visual groups",
                "full_run": "Not authorized by this launcher; requires smoke and fresh-process reload review"}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    command = "#!/usr/bin/env bash\nset -euo pipefail\n"
    command += "cd " + shlex.quote(str(cwd)) + "\n"
    for key, value in overrides.items():
        command += "export " + key + "=" + shlex.quote(value) + "\n"
    command += "RUN=" + shlex.quote(str(run)) + "\n"
    command += "trap 'rc=$?; printf \"%s\\n\" \"$rc\" > \"$RUN/exit_code\"; date -Is > \"$RUN/finished_at\"' EXIT\n"
    command += "date -Is > \"$RUN/started_at\"\n"
    command += " ".join(shlex.quote(arg) for arg in args) + "\n"
    (run / "cmd.sh").write_text(command)
    subprocess.run(["bash", "-n", str(run / "cmd.sh")], check=True)
    with (run / "run.log").open("xb") as output:
        process = subprocess.Popen(["setsid", "nohup", "bash", str(run / "cmd.sh")],
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   cwd=str(run), env=env)
    (run / "pid").write_text(str(process.pid) + "\n")
    print("LAUNCHED pid={} gpu={} uuid={}".format(process.pid, index, uuid), flush=True)
    print("RUN_LOG:", run / "run.log", flush=True)
    print("Launch acknowledgement only; training success requires status/reload verification.", flush=True)


if __name__ == "__main__":
    main()
