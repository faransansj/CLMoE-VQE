"""Re-evaluate the completed ER smoke checkpoint without changing its run."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def main():
    run = Path.home() / "midori/runs/er-smoke-20261027-175428-847318"
    assert run.parent.resolve() == Path("/data/midori/runs")
    assert (run / "exit_code").read_text().strip() == "0"
    manifest = json.loads((run / "manifest.json").read_text())
    expected = json.loads((run / "snap/results_matrix.json").read_text())["q_causal"]
    assert len(expected) == 10 and all(math.isfinite(v) for v in expected.values())
    checkpoint = run / "snap/q_causal_LAST.pth"
    assert checkpoint.is_file()
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(manifest["gpu_index"]),
        "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
        "--format=csv,noheader,nounits"], text=True)
    print("GPU:", gpu, "COMPUTE_APPS:", apps, flush=True)
    index, uuid, memory, utilization = [x.strip() for x in gpu.strip().split(",")]
    assert uuid == manifest["gpu_uuid"]
    if int(memory) >= 1024 or uuid in apps:
        raise SystemExit("ORIGINAL_GPU_BUSY: no process stopped; retry later")
    out = run.parent / ("er-reload-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    print("EVAL_RUN:", out, flush=True)
    (out / "check_er_reload.py").write_bytes(Path(__file__).read_bytes())
    (out / "gpu.txt").write_text(gpu + "\nCOMPUTE_APPS\n" + apps)
    os.environ.update(manifest["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES=index, WANDB_DIR=str(out))
    code = run / "code"
    sys.path[:0] = [str(code), str(code / "VL-T5/src")]
    os.chdir(code / "VL-T5")
    argv = manifest["argv"]
    flags = argv[argv.index("src/models/ce_buffer.py") + 1:]
    sys.argv = [__file__] + [x for x in flags if x not in ("--from_scratch", "--now_train")]
    sys.argv[sys.argv.index("--output") + 1] = str(out)
    import torch
    import torch.distributed as dist
    from models import ce_buffer as er
    args = er.parse_args()
    args.gpu = args.rank = args.local_rank = 0
    args.world_size = 1
    er.args = args
    assert args.distributed and args.multiGPU and args.load is None
    assert not args.from_scratch and not args.now_train
    assert args.model_name == "buffer_ce_t5" and args.proto_type == "both"
    assert args.valid_topk == args.valid_batch_size == 100
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    dist.init_process_group("nccl", init_method=(out / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        trainer = er.Trainer(args, er.All_task, train=False)
        state = torch.load(str(checkpoint), map_location="cpu")
        trainer.model.load_state_dict(state, strict=True)
        del state
        print("STRICT_RELOAD_OK", checkpoint, flush=True)
        assert list(expected) == list(trainer.task_list)
        scores = {}
        for task in trainer.task_list:
            loader = er.get_loader_test(args, trainer.coco_Ours, [], trainer.test_dset,
                split=args.test, mode="val", batch_size=args.valid_batch_size,
                distributed=args.distributed, gpu=args.gpu, workers=4,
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
        report = {"source_run": str(run), "checkpoint": str(checkpoint),
                  "expected": expected, "actual": scores, "exact_score_match": passed,
                  "scorer": "VQAEvaluator.evaluate_raw", "test_topk_per_task": 100}
        (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        assert passed, "RELOAD_SCORE_MISMATCH: preserve outputs and inspect before full training"
        print("RELOAD_GATE_PASS: strict load, 10 tasks, 100 questions/task, exact scores", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
