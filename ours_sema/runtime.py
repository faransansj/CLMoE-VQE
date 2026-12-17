"""SEMA run instrumentation without changing optimization or native scores.

Timing is synchronized device compute including input transfer, excluding data
loader wait. The first ten batches of each stage/phase are excluded; a shorter
smoke has null means, never a fabricated zero-duration observation. Native
storage is null until the passive final full-network checkpoint is written.
"""
import json
import time
from pathlib import Path

import torch

from ours_core.metrics import sema_curves


class BatchTimer:
    def __init__(self, device, warmup=10):
        self.device = torch.device(device)
        self.warmup = warmup
        self.batches = 0
        self.measured_batches = 0
        self.images = 0
        self.seconds = 0.0

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def start(self):
        self.sync()
        return time.perf_counter()

    def stop(self, start, images):
        self.sync()
        seconds = time.perf_counter() - start
        self.batches += 1
        if self.batches > self.warmup:
            self.measured_batches += 1
            self.images += images
            self.seconds += seconds

    def report(self):
        return {"warmup_batches": self.warmup, "observed_batches": self.batches,
                "measured_batches": self.measured_batches, "measured_images": self.images,
                "seconds": self.seconds,
                "seconds_per_batch": self.seconds / self.measured_batches if self.measured_batches else None,
                "ms_per_image": 1000 * self.seconds / self.images if self.images else None}


def start_stage(model):
    model._stage_started = time.perf_counter()
    model._train_timers = {}
    model._training_parameter_counts = {}
    model._inference_timer = BatchTimer(model._device)
    if model._device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model._device)


def resource_report(model):
    network = model._network
    report = {
        "stage_wall_seconds": time.perf_counter() - model._stage_started,
        "total_parameters": sum(p.numel() for p in network.parameters()),
        "currently_trainable_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
        "training_parameter_counts": model._training_parameter_counts,
        "training": {phase: timer.report() for phase, timer in model._train_timers.items()},
        "inference": model._inference_timer.report(),
        "timing_scope": "synchronized transfer+compute, excludes loader wait; warmup per stage/phase",
        "peak_allocated_bytes": None, "peak_reserved_bytes": None,
    }
    if model._device.type == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(model._device)
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(model._device)
    if hasattr(model, "bank"):
        report["deployed_parameters"] = sum(model.bank.expert_parameter_count(e) for e in range(model.bank.num_experts))
        report["stored_parameters"] = report["deployed_parameters"]
        report["storage_scope"] = "expert_bank_only_excludes_frozen_base"
        report["router_memory_bytes"] = model.router.memory_bytes()
        report["router_coefficient_bytes"] = sum(t.numel() * t.element_size() for t in (model.router.weight, model.router.center, model.router.prior) if t is not None)
        report["experts"] = model.bank.num_experts
    else:
        report["deployed_parameters"] = sum(p.numel() for name, p in network.named_parameters()
                                            if "functional" in name or name.startswith("fc.")
                                            or ("router" in name and not model.args.get("ft_adapter", False)))
        report["stored_parameters"] = getattr(model, "_native_saved_parameters", None)
        report["storage_scope"] = ("full_native_network_including_frozen_base_and_rd"
                                   if report["stored_parameters"] is not None else "no_checkpoint_at_this_stage")
        report["rd_parameters"] = sum(p.numel() for name, p in network.named_parameters() if ".rd" in name)
        report["adapters_per_block"] = {name: len(module.adapters) for name, module in network.named_modules() if hasattr(module, "adapters")}
        report["router_memory_bytes"] = None
        report["router_coefficient_bytes"] = None
    return report


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (Path, torch.device)):
        return str(value)
    raise TypeError(type(value).__name__)


def write_stage_metrics(run_dir, task, cnn_accy, nme_accy, history, model):
    """Preserve the exact native dictionary; supplement, never replace, it."""
    if not hasattr(model, "bank") and task == model.args.get("max_tasks", model.args["nb_tasks"]) - 1:
        from ours_sema.native_checkpoint import save_native_final
        save_native_final(model, run_dir, cnn_accy)
    history.append(cnn_accy)
    record = {"task": task, "cnn_accy": cnn_accy, "nme_accy": nme_accy,
              "curves": sema_curves(history), "resources": resource_report(model)}
    if hasattr(model, "last_prediction_sha256"):
        record["prediction_sha256"] = model.last_prediction_sha256
        record["evaluation_count"] = model.last_evaluation_count
        record["checkpoint"] = (str(Path(run_dir) / f"ours_task_{task}.pth") if hasattr(model, "bank")
                                else getattr(model, "_native_checkpoint", None))
    with (Path(run_dir) / "stage_metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, default=json_default, allow_nan=False) + "\n")
    return record
