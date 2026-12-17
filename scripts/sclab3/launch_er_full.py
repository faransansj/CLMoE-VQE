"""S10: start the approved full ER pilot from the verified smoke source snapshot."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from datetime import datetime


def main():
    root = Path.home() / "midori"
    runs = root / "runs"
    assert runs.resolve() == Path("/data/midori/runs")
    smoke = runs / "er-smoke-20261027-175428-847318"
    reload_run = runs / "er-reload-20261027-204025-704923"
    manifest = json.loads((smoke / "manifest.json").read_text())
    verified = json.loads((reload_run / "verification.json").read_text())
    matrix = json.loads((smoke / "snap/results_matrix.json").read_text())
    assert (smoke / "exit_code").read_text().strip() == "0"
    assert verified["exact_score_match"] is True
    assert Path(verified["source_run"]).resolve() == smoke.resolve()
    assert Path(verified["checkpoint"]).resolve() == (smoke / "snap/q_causal_LAST.pth").resolve()
    assert verified["actual"] == verified["expected"] == matrix["q_causal"]
    assert len(matrix) == len(matrix["q_causal"]) == 10
    assert manifest["revision"] == "14b1feb21bf57342bcde17b13bedd8d76465e21d"
    patch = (smoke / "source.patch").read_bytes()
    assert hashlib.sha256(patch).hexdigest() == manifest["source_patch_sha256"] == "2346f2b81cae346bc05a2c46e98c3f8b09810c999a1cce2b50d6d8d451c304bb"
    helper = root / "src/tools/s09r-er-smoke-s5FzFEnV/launch_er_smoke.py"
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == "b58ea0ddad7b7f5f21d9b75198907e280545b86f96953b38974ec02bc0726c54"
    spec = importlib.util.spec_from_file_location("verified_smoke_launcher", str(helper))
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
    run = runs / ("er-full-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(exist_ok=False)
    print("RUN:", run, flush=True)
    (run / "launch_er_full.py").write_bytes(Path(__file__).read_bytes())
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
    argv = list(manifest["argv"])
    for flag, value in (("--train_topk", "160"), ("--valid_topk", "100")):
        pos = argv.index(flag)
        assert argv[pos + 1] == value
        del argv[pos:pos + 2]
    for flag, old, new in (("--epochs", "1", "3"), ("--output", str(smoke / "snap"), str(run / "snap")),
                           ("--experiment_name", smoke.name, run.name), ("--exp_grp", "ER_SMOKE_PUBLIC_CODE", "ER_FULL_PUBLIC_CODE")):
        pos = argv.index(flag)
        assert argv[pos + 1] == old
        argv[pos + 1] = new
    argv = ["--master_port=" + str(29500 + index) if x.startswith("--master_port=") else x for x in argv]
    overrides = dict(manifest["environment"], CUDA_VISIBLE_DEVICES=str(index),
        PYTHONPATH=str(code) + ":" + str(code / "VL-T5/src"), WANDB_DIR=str(run))
    env = dict(os.environ, **overrides)
    cwd = code / "VL-T5"
    probe = ("import google.protobuf, torch, transformers; import models.ce_buffer; "
             "assert google.protobuf.__version__ == '3.20.3'; "
             "from tokenization import VLT5TokenizerFast; "
             "t=VLT5TokenizerFast.from_pretrained('t5-base',local_files_only=True); "
             "assert t.decode(t.encode('what color is the car'),skip_special_tokens=True).strip()=='what color is the car'; "
             "from param import parse_args; a=parse_args(); "
             "assert a.train_topk == a.valid_topk == -1 and a.epochs == 3; "
             "assert a.from_scratch and a.load is None and a.checkpoint == 'None'; "
             "print('FULL_PREFLIGHT_OK',torch.__version__,transformers.__version__,'epochs',a.epochs,'caps',a.train_topk,a.valid_topk,flush=True)")
    flags = argv[argv.index("src/models/ce_buffer.py") + 1:]
    subprocess.run([argv[0], "-c", probe] + flags, cwd=str(cwd), env=env, check=True)
    with (run / "pip-freeze.txt").open("x") as stream:
        subprocess.run([argv[0], "-m", "pip", "freeze"], stdout=stream, check=True)
    manifest.update(kind="full-standard-public-code-pilot", argv=argv, environment=overrides,
        gpu_index=index, gpu_uuid=uuid, training_cap="none (-1)", test_cap="none (-1)",
        full_run="Approved after ER smoke and S09x exact-score reload", smoke_run=str(smoke), reload_run=str(reload_run))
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
