"""Approved ours VL-T5 profiles; native SCoT contracts remain read-only."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose_scot_predictions import require, sha256
from scot_protocol import (PROTOCOLS, authenticate_readiness as authenticate_scot,
                           matrix_metrics, native_flags, profile, selected_ids)


def ours_config(ready, protocol, fold, scope, lr=1e-4, mode="expand", eval_split="both",
                task_order="native"):
    require(task_order in ("native", "reverse"), "Unknown task order")
    if task_order == "reverse":
        require(fold is None and scope == "full" and mode == "expand" and protocol.endswith("-standard"),
                "Reverse order is approved for full standard expand runs only")
    require(mode in ("expand", "no_expansion"), "Unknown ours mode")
    require(eval_split in ("test", "val", "both"), "Unknown evaluation split")
    require(lr in (1e-4, 3e-4, 1e-3), "Unapproved learning rate")
    require(lr == 1e-4 or (protocol == "vqav2-standard" and eval_split == "val"),
            "LR sensitivity runs must be validation-only VQAv2 standard")
    config = profile(ready, protocol, fold, scope)
    config.update(memory=False, lr=lr, mode=mode, eval_split=eval_split,
                  module=("vqacl_comp_ours" if config["has_composition"] else "vqacl_ours")
                  if config["dataset"] == "vqav2" else "nextqa_ours",
                  router_memory=500 if config["dataset"] == "vqav2" else 62)
    if task_order == "reverse":
        config["tasks"] = list(reversed(config["tasks"]))
        config["task_order"] = "reverse"
    return config


def ours_flags(config, snap):
    flags = native_flags(config, snap)
    flags[flags.index("--lr") + 1] = str(config["lr"])
    flags += ["--ours_mode", config["mode"], "--ours_router_memory", str(config["router_memory"]),
              "--ours_eval_split", config["eval_split"], "--ours_rank", "8", "--ours_alpha", "16"]
    require("--memory" not in flags, "Replay is forbidden for ours")
    if config.get("task_order") == "reverse":
        flags += ["--ours_task_order", "reverse"]
    return flags


def file_hashes(root):
    root = Path(root)
    return {str(path.relative_to(root)): sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()}


def authenticate_readiness(path):
    path = Path(path).resolve(strict=True)
    ready = json.loads(path.read_text())
    require(ready.get("kind") == "ours-vlt5-readiness" and ready.get("ok") is True,
            "Ours preparation did not pass")
    original = Path(ready["base_readiness"])
    require(sha256(original) == ready["base_readiness_sha256"], "Base readiness changed")
    native = authenticate_scot(original, "public")
    for key in ("dataset", "datasets", "model", "tasks", "groups", "selection", "model_files_sha256"):
        require(ready[key] == native[key], "Ours changed native readiness field: " + key)
    code = Path(ready["code"]).resolve(strict=True)
    require(code == path.parent / "sources" / ready["dataset"], "Source outside campaign root")
    require(file_hashes(code) == ready["files_sha256"], "Ours source inventory/hash changed")
    for link, target in (("datasets", ready["datasets"]), ("models/t5-base", ready["model"])):
        require((code / link).is_symlink() and (code / link).resolve(strict=True) == Path(target).resolve(strict=True),
                "Ours asset link changed: " + link)
    return ready


def assert_triangle(matrix, tasks):
    return matrix_metrics(matrix, tasks)
