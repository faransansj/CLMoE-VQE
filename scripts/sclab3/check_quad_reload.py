"""Re-evaluate the completed QUAD paper_acd smoke on an automatically free GPU."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def evaluate_checkpoint(trainer, quad, args, expected, checkpoint, out, source_run):
    import torch
    state = torch.load(str(checkpoint), map_location="cpu")
    trainer.model.load_state_dict(state, strict=True)
    del state
    print("STRICT_RELOAD_OK", checkpoint, flush=True)
    assert list(expected) == list(trainer.task_list)
    scores = {}
    for task in trainer.task_list:
        loader = quad.get_loader_test(args, trainer.coco_Ours, [], trainer.test_dset,
            split=args.test, mode="val", batch_size=args.valid_batch_size,
            distributed=args.distributed, gpu=args.gpu, workers=args.num_workers,
            topk=args.valid_topk, task=task)
        predictions = trainer.predict(loader)
        ids = [row["question_id"] for row in loader.dataset.data]
        assert len(ids) == len(set(ids)) == 100
        assert set(predictions) == set(ids), "Prediction coverage mismatch: " + task
        (out / (task + "-predictions.json")).write_text(json.dumps(predictions) + "\n")
        score = loader.evaluator.evaluate_raw(predictions)["overall"]
        assert math.isfinite(score), task
        scores[task] = score
        print("RELOAD_SCORE", task, score, "expected", expected[task], flush=True)
        del loader
    passed = scores == expected
    report = {"source_run": str(source_run), "checkpoint": str(checkpoint),
        "expected": expected, "actual": scores, "exact_score_match": passed,
        "scorer": "VQAEvaluator.evaluate_raw", "test_topk_per_task": 100}
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    assert passed, "RELOAD_SCORE_MISMATCH: preserve outputs and inspect before full training"
    print("RELOAD_GATE_PASS: strict load, 10 tasks, 100 questions/task, exact scores", flush=True)


def main():
    root = Path.home() / "midori"
    run = root / "runs/quad-paper-smoke-20261028-122718-178078"
    assert run.parent.resolve() == Path("/data/midori/runs")
    assert (run / "exit_code").read_text().strip() == "0"
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["revision"] == "14b1feb21bf57342bcde17b13bedd8d76465e21d"
    assert manifest["source_patch_sha256"] == hashlib.sha256((run / "source.patch").read_bytes()).hexdigest() == "dd665ef1ead8ce8aa0e61bd5c50cd03815a7e08fefb61259b31cceb2f0631bf1"
    expected = json.loads((run / "snap/results_matrix.json").read_text())["q_causal"]
    assert len(expected) == 10 and all(math.isfinite(v) for v in expected.values())
    checkpoint = run / "snap/q_causal_LAST.pth"
    assert checkpoint.is_file()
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
    out = run.parent / ("quad-paper-reload-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    print("EVAL_RUN:", out, flush=True)
    (out / "check_quad_reload.py").write_bytes(Path(__file__).read_bytes())
    (out / "gpu.txt").write_text("index={}\nuuid={}\n".format(index, uuid))
    (out / "gpu-inventory.txt").write_text(gpu_csv + "\nCOMPUTE_APPS\n" + app_csv)
    os.environ.update(manifest["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES=str(index), WANDB_DIR=str(out))
    code = run / "code"
    sys.path[:0] = [str(code), str(code / "VL-T5/src")]
    os.chdir(code / "VL-T5")
    argv = manifest["argv"]
    flags = argv[argv.index("src/models/ours.py") + 1:]
    sys.argv = [__file__] + [x for x in flags if x not in ("--from_scratch", "--now_train")]
    sys.argv[sys.argv.index("--output") + 1] = str(out)
    (out / "evaluation-args.json").write_text(json.dumps(sys.argv, indent=2) + "\n")
    import torch
    import torch.distributed as dist
    from models import ours as quad
    args = quad.parse_args()
    args.gpu = args.rank = args.local_rank = 0
    args.world_size = 1
    quad.args = args
    assert args.distributed and args.multiGPU and args.load is None
    assert not args.from_scratch and not args.now_train
    assert args.model_name == "distill_t5" and args.proto_type == "both"
    assert args.type_dist == "paper_acd" and args.memory and args.share_img_input
    assert args.same_mem_category == "obj_match" and args.order == "default"
    assert args.valid_topk == args.valid_batch_size == 100
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    dist.init_process_group("nccl", init_method=(out / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        trainer = quad.Trainer(args, quad.get_task_order(args.order), train=False)
        (out / "model-config.json").write_text(trainer.config.to_json_string())
        evaluate_checkpoint(trainer, quad, args, expected, checkpoint, out, run)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
