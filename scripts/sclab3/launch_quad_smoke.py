"""S12c: freeze the verified paper_acd port and launch the native QUAD smoke."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from datetime import datetime

REVISION = "14b1feb21bf57342bcde17b13bedd8d76465e21d"
PATCH_SHA = "dd665ef1ead8ce8aa0e61bd5c50cd03815a7e08fefb61259b31cceb2f0631bf1"


def main():
    root = Path.home() / "midori"
    repo, runs = root / "src/QUAD-14b1feb", root / "runs"
    python = Path("/data/midori/envs/quad-py38/bin/python")
    datasets = root / "vqa-paper-data/datasets"
    record = runs / "s12b-quad-patch-20261028-120338-hGYjYZ"
    assert runs.resolve() == Path("/data/midori/runs")
    assert python.is_file() and datasets.is_dir()
    assert (record / "status").read_text().strip() == "CPU_CHECK_PASS"
    assert hashlib.sha256((record / "after.patch").read_bytes()).hexdigest() == PATCH_SHA
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == REVISION
    diff_args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color",
                 "--src-prefix=a/", "--dst-prefix=b/", "--full-index", "--binary", "HEAD"]
    patch = subprocess.check_output(["git", "-C", str(repo)] + diff_args)
    assert hashlib.sha256(patch).hexdigest() == PATCH_SHA, "SOURCE_STATE_MISMATCH"
    helper = root / "src/tools/s09r-er-smoke-s5FzFEnV/launch_er_smoke.py"
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == "b58ea0ddad7b7f5f21d9b75198907e280545b86f96953b38974ec02bc0726c54"
    spec = importlib.util.spec_from_file_location("verified_gpu_selector", str(helper))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    gpu_csv = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    app_csv = subprocess.check_output(["nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    print("GPU INVENTORY\n" + gpu_csv + "COMPUTE APPS\n" + app_csv, flush=True)
    selected = module.select_gpu(gpu_csv, app_csv)
    if selected is None:
        print("NO_FREE_GPU", flush=True)
        raise SystemExit(2)
    index, uuid = selected
    free = shutil.disk_usage(runs).free
    required = 10 * 898286038 + 2 * 1024**3
    print("DISK_BYTES free=", free, "required=", required, flush=True)
    assert free >= required
    run = runs / ("quad-paper-smoke-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(exist_ok=False)
    print("RUN:", run, flush=True)
    (run / "launch_quad_smoke.py").write_bytes(Path(__file__).read_bytes())
    (run / "source.patch").write_bytes(patch)
    shutil.copyfile(record / "cpu-check.log", run / "prior-cpu-check.log")
    with (run / "source.tar").open("xb") as stream:
        subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", REVISION], stdout=stream, check=True)
    code = run / "code"
    code.mkdir()
    subprocess.run(["tar", "-xf", str(run / "source.tar"), "-C", str(code)], check=True)
    subprocess.run(["git", "apply", str(run / "source.patch")], cwd=str(code), check=True)
    (code / "datasets").symlink_to(datasets, target_is_directory=True)
    overrides = {"CUDA_VISIBLE_DEVICES": str(index), "PYTHONPATH": str(code) + ":" + str(code / "VL-T5/src"),
        "QUAD_DATASETS": str(datasets), "HF_HOME": "/data/midori/hf_cache",
        "TRANSFORMERS_CACHE": "/data/midori/hf_cache/transformers", "WANDB_MODE": "offline",
        "WANDB_DIR": str(run), "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"}
    env = dict(os.environ, **overrides)
    cwd = code / "VL-T5"
    flags = ["--distributed", "--multiGPU", "--train", "karpathy_train", "--valid", "karpathy_val",
        "--test", "karpathy_test", "--optim", "adamw", "--warmup_ratio", "0.1", "--clip_grad_norm", "5",
        "--lr", "1e-4", "--epochs", "1", "--num_workers", "4", "--backbone", "t5-base",
        "--output", str(run / "snap"), "--num_beams", "5", "--batch_size", "40", "--valid_batch_size", "100",
        "--from_scratch", "--m_size", "5000", "--memory", "--comp_cate", "G-1", "--now_train",
        "--model_name", "distill_t5", "--reg_loss", "l2", "--proto_type", "both", "--lwf_lambda", "0.1",
        "--weight_ce", "0.1", "--share_img_input", "--type_dist", "paper_acd", "--order", "default",
        "--same_mem_category", "obj_match", "--train_topk", "160", "--valid_topk", "100",
        "--experiment_name", run.name, "--exp_grp", "QUAD_PAPER_PORT_SMOKE"]
    argv = [str(python), "-m", "torch.distributed.launch", "--nproc_per_node=1",
            "--master_port=" + str(29500 + index), "src/models/ours.py"] + flags
    probe = ("import google.protobuf, torch, transformers; import models.ours; "
        "assert google.protobuf.__version__ == '3.20.3'; "
        "from param import parse_args; from trainer_base import TrainerBase; "
        "a=parse_args(); a.gpu=0; b=TrainerBase(a,train=False); c=b.create_config(); t=b.create_tokenizer(); "
        "assert t.decode(t.encode('what color is the car'),skip_special_tokens=True).strip()=='what color is the car'; "
        "assert a.type_dist=='paper_acd' and a.same_mem_category=='obj_match' and a.proto_type=='both'; "
        "assert a.memory and a.share_img_input and a.from_scratch and not a.fp16; "
        "assert (a.epochs,a.train_topk,a.valid_topk,a.batch_size)==(1,160,100,40); "
        "assert a.lwf_lambda==0.1; "
        "from pathlib import Path; (Path(a.output).parent/'preflight-model-config.json').write_text(c.to_json_string()); "
        "print('QUAD_PREFLIGHT_OK',torch.__version__,transformers.__version__,'epochs',a.epochs,'caps',a.train_topk,a.valid_topk,'config_num_beams',c.num_beams,'projector',getattr(c,'mm_projector_type','linear'),flush=True)")
    subprocess.run([str(python), "-c", probe] + flags, cwd=str(cwd), env=env, check=True)
    with (run / "pip-freeze.txt").open("x") as stream:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=stream, check=True)
    manifest = {"kind": "QUAD-paper-based-port-smoke-only", "revision": REVISION, "source_patch_sha256": PATCH_SHA,
        "argv": argv, "environment": overrides, "gpu_index": index, "gpu_uuid": uuid, "cpu_check_record": str(record),
        "seed_default": 66666, "ifseed": False, "replay_selection_seed": "seed + task_idx (native ours.py)",
        "training_cap": "160 per visual group, including replay", "test_cap": "100 per task",
        "scorer": "VQAEvaluator.evaluate_raw annotator consensus",
        "decoding": "num_beams flag=5 not forwarded; preflight-model-config.json records config defaults",
        "port_conventions": ["encoder self-attention CE only", "same replay inputs; student autograd in eval mode",
            "soft token CE with inherited stored-answer prefix", "category matching repaired; no old feature replay I/O",
            "answer/category/image-ID metadata remain; not pure questions-only storage"],
        "paper_differences": "launcher AdamW/batch40/lambda0.1; config default linear projector; recognition val -9",
        "logging_caveat": "native Loss_mem is a zero placeholder, not QR/ACD; do not interpret it as distillation loss",
        "unused_in_paper_acd": ["reg_loss", "weight_ce", "temp_kl"],
        "full_run": "Not launched; requires 10-task smoke and fresh-process reload gates"}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (run / "gpu.txt").write_text("index={}\nuuid={}\n".format(index, uuid))
    (run / "gpu-inventory.txt").write_text(gpu_csv + "\nCOMPUTE_APPS\n" + app_csv)
    command = "#!/usr/bin/env bash\nset -euo pipefail\ncd " + shlex.quote(str(cwd)) + "\n"
    for key, value in overrides.items():
        command += "export " + key + "=" + shlex.quote(value) + "\n"
    command += "RUN=" + shlex.quote(str(run)) + "\n"
    command += "trap 'rc=$?; printf \"%s\\n\" \"$rc\" > \"$RUN/exit_code\"; date -Is > \"$RUN/finished_at\"' EXIT\n"
    command += "date -Is > \"$RUN/started_at\"\n" + " ".join(shlex.quote(x) for x in argv) + "\n"
    (run / "cmd.sh").write_text(command)
    subprocess.run(["bash", "-n", str(run / "cmd.sh")], check=True)
    with (run / "run.log").open("xb") as stream:
        process = subprocess.Popen(["setsid", "nohup", "bash", str(run / "cmd.sh")],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(run), env=env)
    (run / "pid").write_text(str(process.pid) + "\n")
    print("LAUNCHED pid={} gpu={} uuid={}".format(process.pid, index, uuid), flush=True)
    print("RUN_LOG:", run / "run.log", flush=True)
    print("Launch acknowledgement only; GPU training and reload success remain unverified.", flush=True)


if __name__ == "__main__":
    main()
