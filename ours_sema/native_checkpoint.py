"""Passive final native SEMA/FT snapshot and trusted fresh-process exact reload.

The checkpoint stores the real network object, including frozen backbone,
functional adapters, global head, RD modules and plain Records state. It is not
an adapter-only checkpoint and never serializes a learner or a DataLoader.
Only our run-owned, SHA-256-authenticated pickle may be loaded by this CLI.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

STORAGE_SCOPE = "full_native_network_including_frozen_base_and_rd"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def network_sha256(network):
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(str(value.dtype).encode() + b"\0")
        digest.update(str(tuple(value.shape)).encode() + b"\0")
        digest.update(memoryview(value.numpy()).cast("B"))
    return digest.hexdigest()


def begin_native_evaluation(model):
    # Restore this state immediately before fresh evaluation, after constructors
    # have consumed their own randomness. Eval itself does not alter training.
    model._native_evaluation_rng = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }
    model._native_evaluation_known_classes = model._known_classes


def record_native_evaluation(model, indices, predictions, targets):
    model.last_evaluation = {"indices": np.asarray(indices), "predictions": np.asarray(predictions),
                             "targets": np.asarray(targets)}
    digest = hashlib.sha256()
    for name, value in sorted(model.last_evaluation.items()):
        digest.update(name.encode() + b"\0")
        digest.update(np.asarray(value, dtype="<i8").tobytes())
    model.last_prediction_sha256 = digest.hexdigest()
    model.last_evaluation_count = len(targets)


def save_native_final(model, run_dir, cnn_accy):
    from ours_sema.runtime import json_default
    run_dir = Path(run_dir)
    checkpoint = run_dir / "native_final.pth"
    count = sum(parameter.numel() for parameter in model._network.parameters())
    network_digest = network_sha256(model._network)
    state = {
        "format_version": 1, "storage_scope": STORAGE_SCOPE, "network": model._network,
        "args": json.loads(json.dumps(model.args, default=json_default, allow_nan=False)),
        "task": model._cur_task, "total_classes": model._total_classes,
        "evaluation_known_classes": model._native_evaluation_known_classes,
        "class_order": [int(value) for value in model.data_manager._class_order],
        "evaluation_rng": model._native_evaluation_rng,
        "cnn_accy": json.loads(json.dumps(cnn_accy, default=json_default, allow_nan=False)),
        "prediction_sha256": model.last_prediction_sha256,
        "evaluation_count": model.last_evaluation_count,
        "stored_parameters": count, "network_state_sha256": network_digest,
    }
    with checkpoint.open("xb") as stream:
        torch.save(state, stream)
    receipt = {"file": checkpoint.name, "sha256": file_sha256(checkpoint),
               "bytes": checkpoint.stat().st_size, "task": model._cur_task,
               "stored_parameters": count, "storage_scope": STORAGE_SCOPE,
               "network_state_sha256": network_digest,
               "prediction_sha256": model.last_prediction_sha256,
               "evaluation_count": model.last_evaluation_count}
    with (run_dir / "native_checkpoint.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    model._native_saved_parameters = count
    model._native_checkpoint = str(checkpoint)
    return receipt


def main():
    from trainer import _set_device, _set_random
    from utils.data_manager import DataManager
    from models.sema import Learner
    from torch.utils.data import DataLoader
    from ours_sema.runtime import json_default, resource_report, start_stage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--expected-stage-metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions", required=True)
    cli = parser.parse_args()
    args = json.loads(Path(cli.config).read_text())
    if args["model_name"] != "sema":
        parser.error("Native reload requires model_name=sema (including ft_adapter)")
    checkpoint = Path(cli.checkpoint).resolve()
    if checkpoint != Path(args["run_dir"]).resolve() / "native_final.pth":
        parser.error("Only this run's own native_final.pth may be loaded")
    if len(cli.checkpoint_sha256) != 64 or file_sha256(checkpoint) != cli.checkpoint_sha256:
        raise RuntimeError("Native checkpoint SHA-256 mismatch before trusted pickle load")
    if not isinstance(args["seed"], list) or len(args["seed"]) != 1:
        parser.error("One seed is required")
    args["seed"] = args["seed"][0]
    if len(args["device"]) != 1:
        parser.error("One allocated device is required")
    args["device"] = [int(value) for value in args["device"]]
    _set_random(args["seed"])
    _set_device(args)
    manager = DataManager(args["dataset"], args["shuffle"], args["seed"], args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = manager.nb_classes, manager.nb_tasks
    learner = Learner(args)
    # Preserve serialized placement: network on allocated logical cuda:0 and
    # plain RD Records CPU tensors exactly as saved. Never rebuild Records.
    state = torch.load(checkpoint, weights_only=False)
    if state["format_version"] != 1 or state["storage_scope"] != STORAGE_SCOPE:
        raise RuntimeError("Unsupported native checkpoint format")
    current = json.loads(json.dumps(args, default=json_default, allow_nan=False))
    for key, value in current.items():
        if state["args"].get(key) != value:
            raise RuntimeError("Native checkpoint configuration mismatch: " + key)
    if state["class_order"] != [int(value) for value in manager._class_order]:
        raise RuntimeError("Native checkpoint class order mismatch")
    learner._network = state["network"]
    learner._cur_task = state["task"]
    learner._total_classes = state["total_classes"]
    learner._known_classes = state["evaluation_known_classes"]
    learner.data_manager = manager
    expected_tasks = args.get("max_tasks", manager.nb_tasks)
    if learner._cur_task != expected_tasks - 1:
        raise RuntimeError("Native checkpoint is not the final executed stage")
    total = sum(manager.get_task_size(index) for index in range(expected_tasks))
    if total != learner._total_classes or total - manager.get_task_size(learner._cur_task) != learner._known_classes:
        raise RuntimeError("Native checkpoint class boundaries mismatch")
    count = sum(parameter.numel() for parameter in learner._network.parameters())
    digest = network_sha256(learner._network)
    if count != state["stored_parameters"] or digest != state["network_state_sha256"]:
        raise RuntimeError("Loaded native network tensor identity mismatch")
    dataset = manager.get_dataset(np.arange(total), source="test", mode="test")
    learner.test_loader = DataLoader(dataset, batch_size=args["batch_size"], shuffle=False, num_workers=8)
    start_stage(learner)
    learner._native_saved_parameters = count
    learner._native_checkpoint = str(checkpoint)
    rng = state["evaluation_rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    cnn_accy, nme_accy = learner.eval_task()
    cnn_accy = json.loads(json.dumps(cnn_accy, default=json_default, allow_nan=False))
    rows = [json.loads(line) for line in Path(cli.expected_stage_metrics).read_text().splitlines() if line.strip()]
    if len(rows) != expected_tasks or rows[-1]["task"] != learner._cur_task:
        raise RuntimeError("Incomplete expected native metrics")
    result = {"task": learner._cur_task, "variant": "native", "cnn_accy": cnn_accy,
              "nme_accy": nme_accy, "prediction_sha256": learner.last_prediction_sha256,
              "evaluation_count": learner.last_evaluation_count, "checkpoint": str(checkpoint),
              "checkpoint_sha256": cli.checkpoint_sha256, "network_state_sha256": digest,
              "storage_scope": STORAGE_SCOPE, "stored_parameters": count,
              "resources": resource_report(learner), "reload_exact": True}
    for key in ("cnn_accy", "prediction_sha256", "evaluation_count"):
        if result[key] != rows[-1][key] or result[key] != state[key]:
            raise RuntimeError("Native strict reload mismatch: " + key)
    with Path(cli.predictions).open("xb") as stream:
        np.savez(stream, **learner.last_evaluation)
    with Path(cli.output).open("x") as stream:
        json.dump(result, stream, default=json_default, indent=2, allow_nan=False)
        stream.write("\n")
    print("RELOAD_PASS exact")


if __name__ == "__main__":
    main()
