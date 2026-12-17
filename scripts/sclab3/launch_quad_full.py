"""Start the approved QUAD paper_acd full pilot from the smoke source snapshot."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from datetime import datetime


MEMORY_RUNNER = '''"""Run the unchanged trainer and record this worker's PyTorch CUDA peaks."""
import json
from pathlib import Path
import runpy
import sys

run = Path(__file__).resolve().parent
entry = run / "code/VL-T5/src/models/ours.py"
sys.path.insert(0, str(entry.parent))
runpy.run_path(str(entry), run_name="__main__")
import torch
assert torch.cuda.is_initialized(), "CUDA was not initialized by the trainer"
torch.cuda.synchronize(0)
report = {"device": 0,
    "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
    "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(0),
    "scope": "training worker PyTorch allocator; excludes non-PyTorch CUDA allocations"}
(run / "cuda-memory.json").write_text(json.dumps(report, indent=2) + "\\n")
print("CUDA_MEMORY_PEAK", report, flush=True)
'''


def find_reload(smoke, matrix):
    for candidate in sorted(smoke.parent.glob("quad-paper-reload-*/verification.json"), reverse=True):
        verified = json.loads(candidate.read_text())
        if verified.get("exact_score_match") is not True:
            continue
        if Path(verified["source_run"]).resolve() != smoke.resolve():
            continue
        assert Path(verified["checkpoint"]).resolve() == (smoke / "snap/q_causal_LAST.pth").resolve()
        assert verified["actual"] == verified["expected"] == matrix["q_causal"]
        assert verified["test_topk_per_task"] == 100
        assert verified["scorer"] == "VQAEvaluator.evaluate_raw"
        return candidate.parent, verified
    raise RuntimeError("NO_VERIFIED_RELOAD: full training is gated")


def full_argv(manifest, smoke, run, index):
    argv = list(manifest["argv"])
    assert "src/models/ours.py" in argv
    for flag, value in (("--train_topk", "160"), ("--valid_topk", "100")):
        pos = argv.index(flag)
        assert argv[pos + 1] == value
        del argv[pos:pos + 2]
    for flag, old, new in (("--epochs", "1", "3"),
        ("--output", str(smoke / "snap"), str(run / "snap")),
        ("--experiment_name", smoke.name, run.name),
        ("--exp_grp", "QUAD_PAPER_PORT_SMOKE", "QUAD_PAPER_PORT_FULL")):
        pos = argv.index(flag)
        assert argv[pos + 1] == old
        argv[pos + 1] = new
    return ["--master_port=" + str(29500 + index) if x.startswith("--master_port=") else x for x in argv]


def main():
    root = Path.home() / "midori"
    runs = root / "runs"
    assert runs.resolve() == Path("/data/midori/runs")
    smoke = runs / "quad-paper-smoke-20261028-122718-178078"
    manifest = json.loads((smoke / "manifest.json").read_text())
    matrix = json.loads((smoke / "snap/results_matrix.json").read_text())
    assert (smoke / "exit_code").read_text().strip() == "0"
    assert len(matrix) == len(matrix["q_causal"]) == 10
    assert sum(len(row) for row in matrix.values()) == 55
    assert all(math.isfinite(v) for row in matrix.values() for v in row.values())
    reload_run, verified = find_reload(smoke, matrix)
    print("VERIFIED_RELOAD:", reload_run, flush=True)
    assert manifest["revision"] == "14b1feb21bf57342bcde17b13bedd8d76465e21d"
    patch = (smoke / "source.patch").read_bytes()
    assert hashlib.sha256(patch).hexdigest() == manifest["source_patch_sha256"] == "dd665ef1ead8ce8aa0e61bd5c50cd03815a7e08fefb61259b31cceb2f0631bf1"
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
    required = 10 * (smoke / "snap/q_causal_LAST.pth").stat().st_size + 2 * 1024**3
    print("DISK_BYTES free=", free, "required=", required, flush=True)
    assert free >= required, "Insufficient room for ten checkpoints plus 2 GiB headroom"
    run = runs / ("quad-paper-full-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(exist_ok=False)
    print("RUN:", run, flush=True)
    (run / "launch_quad_full.py").write_bytes(Path(__file__).read_bytes())
    (run / "reload-verification.json").write_text(json.dumps(verified, indent=2) + "\n")
    (run / "source.patch").write_bytes(patch)
    shutil.copyfile(smoke / "source.tar", run / "source.tar")
    code = run / "code"
    code.mkdir()
    subprocess.run(["tar", "-xf", str(run / "source.tar"), "-C", str(code)], check=True)
    subprocess.run(["git", "apply", str(run / "source.patch")], cwd=str(code), check=True)
    datasets = Path(manifest["environment"]["QUAD_DATASETS"])
    assert datasets.is_dir()
    (code / "datasets").symlink_to(datasets, target_is_directory=True)
    for path in code.rglob("*.py"):
        assert path.read_bytes() == (smoke / "code" / path.relative_to(code)).read_bytes(), str(path)
    native_argv = full_argv(manifest, smoke, run, index)
    flags = native_argv[native_argv.index("src/models/ours.py") + 1:]
    overrides = dict(manifest["environment"], CUDA_VISIBLE_DEVICES=str(index),
        PYTHONPATH=str(code) + ":" + str(code / "VL-T5/src"), WANDB_DIR=str(run))
    env = dict(os.environ, **overrides)
    cwd = code / "VL-T5"
    probe = ("import google.protobuf, torch, transformers; import models.ours; "
        "assert google.protobuf.__version__ == '3.20.3'; "
        "from param import parse_args; from trainer_base import TrainerBase; "
        "a=parse_args(); a.gpu=0; b=TrainerBase(a,train=False); c=b.create_config(); t=b.create_tokenizer(); "
        "assert t.decode(t.encode('what color is the car'),skip_special_tokens=True).strip()=='what color is the car'; "
        "assert a.type_dist=='paper_acd' and a.same_mem_category=='obj_match' and a.proto_type=='both'; "
        "assert a.memory and a.share_img_input and a.from_scratch and not a.fp16; "
        "assert a.load is None and a.checkpoint=='None'; "
        "assert (a.epochs,a.train_topk,a.valid_topk,a.batch_size)==(3,-1,-1,40); "
        "assert a.lwf_lambda==0.1 and a.m_size==5000 and a.optim=='adamw' and a.lr==1e-4; "
        "from pathlib import Path; (Path(a.output).parent/'preflight-model-config.json').write_text(c.to_json_string()); "
        "print('QUAD_FULL_PREFLIGHT_OK',torch.__version__,transformers.__version__,'epochs',a.epochs,'caps',a.train_topk,a.valid_topk,'config_num_beams',c.num_beams,'projector',getattr(c,'mm_projector_type','linear'),flush=True)")
    subprocess.run([native_argv[0], "-c", probe] + flags, cwd=str(cwd), env=env, check=True)
    with (run / "pip-freeze.txt").open("x") as stream:
        subprocess.run([native_argv[0], "-m", "pip", "freeze"], stdout=stream, check=True)
    runner = run / "measure_cuda_memory.py"
    runner.write_text(MEMORY_RUNNER)
    argv = list(native_argv)
    argv[argv.index("src/models/ours.py")] = str(runner)
    manifest.update(kind="QUAD-paper-based-port-full-standard-pilot", argv=argv, native_train_argv=native_argv,
        environment=overrides, gpu_index=index, gpu_uuid=uuid, training_cap="none (-1)", test_cap="none (-1)",
        full_run="Approved after 10-task smoke and exact-score fresh-process reload",
        smoke_run=str(smoke), reload_run=str(reload_run),
        memory_measurement="cuda-memory.json: worker PyTorch peak allocated/reserved; not total NVML VRAM")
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
    print("Launch acknowledgement only; full training is not yet verified.", flush=True)


if __name__ == "__main__":
    main()
