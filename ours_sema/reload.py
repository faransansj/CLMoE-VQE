"""Fresh-process strict D reload and routing evaluation.

Run from the patched native tree (plus ours_core and ours_sema on PYTHONPATH):
  python -m ours_sema.reload --config RUN.json --checkpoint RUN/ours_task_1.pth \
      --expected-stage-metrics RUN/stage_metrics.jsonl --output RUN/reload.json

The default native variant checks both exact native cnn_accy and the ordered
index/target/top-k/expert digest. Explicit ablation variants cannot claim a
native reload pass and must not receive --expected-stage-metrics.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from trainer import _set_device, _set_random
from utils.data_manager import DataManager
from ours_sema.learner import Learner
from ours_sema.runtime import json_default, resource_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-stage-metrics")
    parser.add_argument("--variant", choices=("native", "oracle", "random", "uniform"), default="native")
    parser.add_argument("--predictions", help="Optional ordered evaluation arrays (.npz)")
    cli = parser.parse_args()
    if cli.variant != "native" and cli.expected_stage_metrics:
        parser.error("Ablations cannot be compared to native stage metrics")
    with open(cli.config) as stream:
        args = json.load(stream)
    if args["model_name"] != "ours":
        parser.error("This reload entrypoint is only for model_name=ours")
    if isinstance(args["seed"], list):
        if len(args["seed"]) != 1:
            parser.error("D uses one seed per process")
        args["seed"] = args["seed"][0]
    devices = args["device"]
    if not isinstance(devices, list):
        devices = [devices]
    if len(devices) != 1:
        parser.error("D uses exactly one device per process")
    # Native _set_device accepts integer -1 for CPU, but the public configs
    # encode GPU indices as strings. Normalize both scalar and list forms.
    args["device"] = [int(device) for device in devices]
    _set_random(args["seed"])
    _set_device(args)
    manager = DataManager(args["dataset"], args["shuffle"], args["seed"], args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = manager.nb_classes, manager.nb_tasks
    learner = Learner.from_checkpoint(args, cli.checkpoint, manager)
    learner.variant = cli.variant
    cnn_accy, nme_accy = learner.eval_task()
    # JSON normalization converts numpy scalars without changing score values.
    cnn_accy = json.loads(json.dumps(cnn_accy, default=json_default, allow_nan=False))
    result = {"task": learner._cur_task, "variant": cli.variant, "cnn_accy": cnn_accy,
              "nme_accy": nme_accy, "prediction_sha256": learner.last_prediction_sha256,
              "evaluation_count": learner.last_evaluation_count,
              "checkpoint": str(Path(cli.checkpoint).resolve()),
              "resources": resource_report(learner), "reload_exact": None}
    if cli.expected_stage_metrics:
        with open(cli.expected_stage_metrics) as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        matches = [row for row in rows if row["task"] == learner._cur_task]
        if len(matches) != 1:
            raise RuntimeError("Expected exactly one saved metric row for checkpoint stage")
        expected = matches[0]
        for key in ("cnn_accy", "prediction_sha256", "evaluation_count"):
            if result[key] != expected[key]:
                raise RuntimeError("Strict reload mismatch: " + key)
        result["reload_exact"] = True
    output = Path(cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, default=json_default, allow_nan=False, indent=2)
        stream.write("\n")
    if cli.predictions:
        with Path(cli.predictions).open("xb") as stream:
            np.savez(stream, **learner.last_evaluation)
    print("RELOAD_PASS exact" if result["reload_exact"] else "EVALUATION_COMPLETE " + cli.variant)


if __name__ == "__main__":
    main()
