#!/usr/bin/env python3
"""Actual-CUDA implementation diagnostic, NOT a training/accuracy experiment.

Run under the companion sbatch after preparation and exact native patch staging.
The original root is an untouched extraction of the preparation source archive.
Both native versions are imported from source (no copied forward/eval methods).
Synthetic tensors exercise implementation contracts only. Full training, dataset
metrics, router fitting and fresh-process checkpoint reload remain separate gates.

Records updates occur in original TRAIN-mode forwards, not eval-mode inference;
both modes are observed explicitly. Missing assets/errors produce ok=false JSON.
"""
import argparse
import contextlib
import functools
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

REVISION = "5a4551262d659c6d93dd6c50ff814e028554fbf3"
MODELS = {
    "vit_base_patch16_224": "pretrained_vit_b16_224_adapter",
    "vit_base_patch16_224_in21k": "pretrained_vit_b16_224_in21k_adapter",
}
REPO = Path(__file__).resolve().parents[3]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def inventory(root):
    return {str(path.relative_to(root)): digest(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and ".git" not in path.relative_to(root).parts
            and "__pycache__" not in path.parts and path.suffix != ".pyc"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def canonical(value):
    return json.loads(json.dumps(value))


def json_evidence(value):
    """Keep failures containing NaN/Inf representable in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {key: json_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_evidence(item) for item in value]
    return value


@contextlib.contextmanager
def native_imports(root):
    """Isolate native absolute imports without replacing any algorithm."""
    prefixes = ("backbone", "models", "utils", "ours_sema")
    def belongs(name):
        return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
    saved = {name: module for name, module in sys.modules.items() if belongs(name)}
    old_path = list(sys.path)
    for name in saved:
        del sys.modules[name]
    sys.path[:0] = [str(root), str(REPO)]
    try:
        yield
    finally:
        for name in list(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(saved)
        sys.path[:] = old_path


def source_module(root, name):
    path = root / (name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == path.resolve(), "wrong native source import")
    return module


def source_gate(args, observed):
    preparation = json.loads((args.work_root / "d/preparation/prepare.json").read_text())
    receipt = preparation["assets"]["source"]
    require(receipt["ok"] and receipt["revision"] == REVISION, "source preparation not approved")
    archive = Path(receipt["archive"])
    observed["archive_sha256"] = digest(archive)
    require(observed["archive_sha256"] == receipt["archive_sha256"], "source archive changed")
    patch = REPO / "patches/sema-5a45512/0001-execution.patch"
    observed["patch_sha256"] = digest(patch)
    expected = {}
    with tarfile.open(archive) as stream:
        require(stream.pax_headers.get("comment") == REVISION, "wrong source git archive commit")
        with tempfile.TemporaryDirectory(prefix="sema-diagnostic-source-") as temporary:
            temporary = Path(temporary)
            for member in stream:
                relative = Path(member.name)
                require(not relative.is_absolute() and ".." not in relative.parts, "unsafe archive path")
                if member.isdir():
                    continue
                require(member.isfile(), "nonregular source archive member")
                content = stream.extractfile(member).read()
                expected[str(relative)] = hashlib.sha256(content).hexdigest()
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            require(inventory(args.original_root) == expected, "original root differs from pinned archive")
            result = subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],
                                    cwd=temporary, text=True, capture_output=True)
            observed["patch_reconstruction"] = {"returncode": result.returncode,
                                                 "stdout": result.stdout, "stderr": result.stderr}
            require(result.returncode == 0, "execution patch reconstruction failed")
            require(inventory(args.native_root) == inventory(temporary),
                    "native root is not exactly pinned source plus approved patch")
    observed["revision"] = REVISION
    observed["original_files"] = expected
    observed["native_files"] = inventory(args.native_root)
    observed["overlay_files"] = {str(path.relative_to(REPO)): digest(path)
                                 for package in ("ours_core", "ours_sema")
                                 for path in sorted((REPO / package).rglob("*.py"))}
    observed["diagnostic_sha256"] = digest(__file__)


def config(root):
    import torch
    result = json.loads((root / "exps/sema_cifar.json").read_text())
    result.update(device=[torch.device("cuda")], seed=1993, ft_adapter=True)
    return result


def seed():
    import torch
    torch.manual_seed(1993)
    torch.cuda.manual_seed_all(1993)


def tensor_identity(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def adapter_observation(root, observed):
    import torch
    from easydict import EasyDict
    with native_imports(root):
        module = source_module(root, "backbone.sema_block")
        args = config(root)
        tuning = EasyDict(d_model=768, ffn_num=args["ffn_num"],
                          ffn_adapter_init_option="lora", ffn_adapter_scalar="0.1",
                          ffn_adapter_layernorm_option="none", rd_dim=args["rd_dim"],
                          buffer_size=args["buffer_size"], exp_threshold=args["exp_threshold"],
                          adapt_start_layer=args["adapt_start_layer"],
                          adapt_end_layer=args["adapt_end_layer"], ft_adapter=True)
        seed()
        model = module.SEMAModules(tuning, layer_id=args["adapt_start_layer"], writer=None).cuda()
        # Nonzero functional weights avoid a vacuous all-zero output comparison.
        with torch.no_grad():
            model.adapters[0].functional.up_proj.weight.normal_(std=0.01)
        images = torch.randn(4, 197, 768, device="cuda")
        counts = {"ae_reconstruction": 0, "records_add": 0, "z_score": 0, "router": 0}
        restorations = []
        def observe_method(owner, name, counter):
            original = getattr(owner, name)
            @functools.wraps(original)
            def wrapped(*values, **kwargs):
                counts[counter] += 1
                return original(*values, **kwargs)
            setattr(owner, name, wrapped)
            restorations.append((owner, name, original))
        adapter = model.adapters[0]
        observe_method(adapter.rd, "compute_reconstruction_loss", "ae_reconstruction")
        observe_method(adapter.rd_loss_record, "add_record", "records_add")
        observe_method(adapter, "get_z_score_deviation", "z_score")
        def router_hook(*unused):
            counts["router"] += 1
        hook = model.router.register_forward_hook(router_hook)
        outputs = {}
        observed["source"] = str(module.__file__)
        observed["functional_state_sha256"] = tensor_identity(adapter.functional.up_proj.weight)
        observed["input_sha256"] = tensor_identity(images)
        observed["modes"] = {}
        try:
            for mode in ("eval", "train"):
                model.train(mode == "train")
                before = dict(counts)
                length = adapter.rd_loss_record.length
                with torch.no_grad():
                    result = model(images)
                torch.cuda.synchronize()
                outputs[mode] = result["func_out"].detach().cpu()
                observed["modes"][mode] = {
                    "calls": {key: counts[key] - before[key] for key in counts},
                    "records_before": length, "records_after": adapter.rd_loss_record.length,
                    "rd_loss": float(result["rd_loss"]), "added": bool(result["added"]),
                    "functional_sha256": tensor_identity(outputs[mode]),
                    "functional_nonzero": bool(torch.count_nonzero(outputs[mode]).item()),
                    "device": str(result["func_out"].device),
                }
        finally:
            hook.remove()
            for owner, name, original in restorations:
                setattr(owner, name, original)
        return outputs


def check_adapters(args, observed):
    import torch
    observed["original"] = {}
    old = adapter_observation(args.original_root, observed["original"])
    observed["patched"] = {}
    new = adapter_observation(args.native_root, observed["patched"])
    observed["exact_functional_equal"] = {mode: torch.equal(old[mode], new[mode]) for mode in old}
    for mode in old:
        original = observed["original"]["modes"][mode]
        patched = observed["patched"]["modes"][mode]
        require(observed["exact_functional_equal"][mode], mode + " functional output changed")
        require(original["functional_nonzero"], "vacuous functional output")
        require(original["calls"]["ae_reconstruction"] == 1 and original["calls"]["router"] == 1,
                "original did not execute actual AE/router")
        require(original["calls"]["z_score"] == 1, "original z-score not observed")
        require(all(value == 0 for value in patched["calls"].values()), "patched FT executed RD/router/Records")
        require(patched["records_before"] == patched["records_after"] == 0, "patched Records mutated")
        require(patched["rd_loss"] == 0 and not patched["added"], "patched FT expansion/loss mismatch")
    require(observed["original"]["modes"]["eval"]["calls"]["records_add"] == 0,
            "original eval unexpectedly updates Records")
    require(observed["original"]["modes"]["train"]["records_after"] == 4,
            "original train Records update not observed")
    observed["scope"] = "Actual single-adapter layer 9; eval and train forward, no learner training"


def model_asset(args, name, observed):
    configs_path = args.work_root / "d/preparation/model-configs.json"
    configs = json.loads(configs_path.read_text())
    prepared = json.loads((args.work_root / "d/preparation/prepare.json").read_text())["assets"][name]
    require(prepared["ok"], "model preparation failed: " + name)
    expected = configs[name]
    require(canonical(prepared["pretrained_cfg"]) == canonical(expected), "prepared config differs")
    download = prepared["download"]
    observed["model_configs_sha256"] = digest(configs_path)
    observed["prepared_cfg"] = expected
    observed["download"] = download
    observed["files"] = {}
    for relative, entry in prepared["files"].items():
        path = Path(download["snapshot"]) / relative if "snapshot" in download else Path(download["path"])
        actual = digest(path)
        observed["files"][str(path)] = actual
        require(actual == entry["sha256"], "prepared model file changed: " + str(path))
    require(observed["files"], "model receipt contains no files")
    return expected


def native_topk(root, observed, patched):
    import torch
    with native_imports(root):
        module = source_module(root, "models.sema")
        seed()
        learner = module.Learner(config(root))
        # Native incremental_train creates a global head before stage-0 training.
        # Construct that same real head without invoking any dataset/training loop.
        learner._network.fc = torch.nn.Linear(768, 200)
        torch.nn.init.kaiming_uniform_(learner._network.fc.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(learner._network.fc.bias)
        learner._network.cuda().eval()
        learner._total_classes = 4
        images = torch.randn(4, 3, 224, 224)
        targets = torch.arange(4)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.arange(4), images, targets),
                                            batch_size=4, shuffle=False, num_workers=0)
        seen = []
        def hook(unused_module, unused_inputs, result):
            seen.append(result["logits"].detach().cpu())
        handle = learner._network.register_forward_hook(hook)
        observed["learner_source"] = str(module.__file__)
        observed["network_type"] = type(learner._network).__name__
        observed["seen_classes"] = learner._total_classes
        observed["topk"] = learner.topk
        try:
            try:
                predicted, true = learner._eval_cnn(loader)
            except RuntimeError as error:
                observed["runtime_error"] = {"type": type(error).__name__, "message": str(error),
                                              "traceback": traceback.format_exc()}
                if patched:
                    raise
                require("selected index k out of range" in str(error), "unexpected original RuntimeError")
            else:
                require(patched, "original four-class evaluation unexpectedly succeeded")
                observed["predictions"] = predicted.tolist()
                observed["targets"] = true.tolist()
                require(predicted.shape == (4, 5), "patched topk shape mismatch")
                require(bool((predicted[:, 4] == -1).all()), "padding is a valid class index")
                require(bool(((predicted[:, :4] >= 0) & (predicted[:, :4] < 4)).all()), "invalid real predictions")
                require(all(sorted(row[:4]) == list(range(4)) for row in predicted.tolist()), "not all seen classes returned")
                require(bool((predicted[:, 0] == seen[0][:, :4].argmax(1).numpy()).all()), "top-1 changed")
                require(true.tolist() == [0, 1, 2, 3], "native target ordering changed")
        finally:
            handle.remove()
        require(len(seen) == 1, "actual native network forward not observed")
        observed["logits_sha256"] = tensor_identity(seen[0])
        observed["logits_shape"] = list(seen[0].shape)
        observed["scope"] = "Actual pretrained SEMAVitNet and native _eval_cnn; synthetic images, no accuracy claim"


def check_topk(args, observed):
    observed["asset"] = {}
    model_asset(args, "vit_base_patch16_224", observed["asset"])
    observed["original"] = {}
    native_topk(args.original_root, observed["original"], False)
    gc.collect()
    observed["patched"] = {}
    native_topk(args.native_root, observed["patched"], True)
    require(observed["original"]["logits_sha256"] == observed["patched"]["logits_sha256"],
            "native original/patched functional logits differ")


def check_ours(args, name, observed):
    import torch
    import timm
    expected = model_asset(args, name, observed)
    with native_imports(args.native_root):
        from ours_sema.learner import Learner
        from ours_sema.vit_ours import state_sha256
        seed()
        options = config(args.native_root)
        options.update(model_name="ours", backbone_type=MODELS[name], device=[torch.device("cpu")])
        learner = Learner(options)
        model, bank = learner._network, learner.bank
        observed["base_identity"] = learner.base_identity
        require(canonical(learner.base_identity["pretrained_cfg"]) == canonical(expected), "ours resolved config drift")
        observed["targets"] = sorted(bank.projections)
        require(set(bank.projections) == {f"blocks.{i}.attn.{p}" for i in range(12) for p in ("q_proj", "v_proj")},
                "not exactly 24 q/v targets")
        require(not any("Adapter" in type(module).__name__ or type(module).__name__ == "SEMAModules"
                        for module in model.modules()), "ours backbone contains native adapters")
        base_parameters = dict(model.named_parameters())
        base_before = state_sha256(base_parameters)
        require(all(not parameter.requires_grad for parameter in base_parameters.values()), "base not frozen")
        source = timm.create_model(name, pretrained=True, num_classes=0).cuda().eval().requires_grad_(False)
        require(canonical(source.pretrained_cfg) == canonical(expected), "reference resolved config drift")
        images = torch.randn(2, 3, 224, 224, device="cuda")
        model.cuda()
        source_parameters = dict(source.named_parameters())
        mismatches = []
        for key, parameter in base_parameters.items():
            source_key = key.replace(".base.", ".")
            reference_parameter = None
            for index, projection in enumerate(("q_proj", "k_proj", "v_proj")):
                if "." + projection + "." in source_key:
                    source_key = source_key.replace("." + projection + ".", ".qkv.")
                    reference_parameter = source_parameters[source_key].chunk(3, dim=0)[index]
                    break
            if reference_parameter is None:
                source_key = source_key.replace(".fc1.", ".mlp.fc1.").replace(".fc2.", ".mlp.fc2.")
                reference_parameter = source_parameters[source_key]
            if not torch.equal(parameter, reference_parameter):
                mismatches.append(key)
        observed["converted_weights"] = {"compared_tensors": len(base_parameters), "mismatches": mismatches}
        require(not mismatches, "converted base weights differ from actual pretrained source")
        with torch.no_grad():
            reference = source(images)
            actual = model(images)
        observed["frozen_forward"] = {"max_abs_error": float((reference - actual).abs().max()),
                                      "exact_equal": torch.equal(reference, actual),
                                      "atol": 0.0002, "rtol": 0.0002}
        torch.testing.assert_close(actual, reference, atol=0.0002, rtol=0.0002)
        del source, reference
        # Exercise the ACTUAL learner head factory on CPU float64, then new GPU
        # float32 head creation after expansion (no factory replacement).
        model.to(device="cpu", dtype=torch.float64)
        learner.boundaries.append(4)
        bank.add_expert()
        cpu_head = bank.modules["heads"][0]
        observed["cpu_head"] = {"device": str(cpu_head.weight.device), "dtype": str(cpu_head.weight.dtype)}
        require(cpu_head.weight.device.type == "cpu" and cpu_head.weight.dtype == torch.float64, "CPU head inheritance failed")
        model.to(device="cuda", dtype=torch.float32)
        learner._device = torch.device("cuda")
        learner.boundaries.append(8)
        bank.add_expert()
        head = bank.modules["heads"][1]
        observed["gpu_head"] = {"device": str(head.weight.device), "dtype": str(head.weight.dtype)}
        require(head.weight.device == model.cls_token.device and head.weight.dtype == model.cls_token.dtype,
                "GPU head inheritance failed")
        require(all(torch.count_nonzero(projection.B[1]).item() == 0 for projection in bank.projections.values()),
                "new B not zero initialized")
        bank.set_active(None)
        with torch.no_grad():
            baseline_logits = head(model(images))
        bank.set_active(1)
        with torch.no_grad():
            zero_logits = head(model(images))
        observed["zero_B_logits_exact_equal"] = torch.equal(baseline_logits, zero_logits)
        require(observed["zero_B_logits_exact_equal"], "zero-B changed logits")
        old_parameters = {f"{key}.{kind}": getattr(projection, kind)[0]
                          for key, projection in bank.projections.items() for kind in ("A", "B")}
        old_parameters.update({"head." + key: value for key, value in cpu_head.named_parameters()})
        old_before = state_sha256(old_parameters)
        new_parameters = {f"{key}.{kind}": getattr(projection, kind)[1]
                          for key, projection in bank.projections.items() for kind in ("A", "B")}
        new_before = state_sha256(new_parameters)
        model.train()
        observed["all_modules_eval_during_autograd"] = all(not module.training for module in model.modules())
        require(observed["all_modules_eval_during_autograd"], "backbone train() enabled training mode")
        optimizer = torch.optim.SGD(bank.trainable_parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
        optimizer.zero_grad(set_to_none=True)
        logits = head(model(images))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1], device="cuda"))
        require(bool(torch.isfinite(loss)), "nonfinite synthetic gradient loss")
        loss.backward()
        gradients = {key: {"present": value.grad is not None,
                           "finite": bool(torch.isfinite(value.grad).all()) if value.grad is not None else False,
                           "nonzero": bool(torch.count_nonzero(value.grad)) if value.grad is not None else False}
                     for key, value in new_parameters.items()}
        observed["new_expert_gradients"] = gradients
        require(all(item["present"] and item["finite"] for item in gradients.values()), "LoRA gradient disconnected/nonfinite")
        require(any(item["nonzero"] for key, item in gradients.items() if key.endswith(".B")), "no B gradient")
        require(all(value.grad is None and not value.requires_grad for value in old_parameters.values()), "old expert got gradients")
        require(all(value.grad is None and not value.requires_grad for value in base_parameters.values()), "base got gradients")
        optimizer.step()
        torch.cuda.synchronize()
        observed["old_expert_unchanged"] = state_sha256(old_parameters) == old_before
        observed["new_expert_changed"] = state_sha256(new_parameters) != new_before
        observed["base_unchanged"] = state_sha256(base_parameters) == base_before
        require(observed["old_expert_unchanged"] and observed["new_expert_changed"] and observed["base_unchanged"],
                "optimizer isolation failed")
        bank.set_active(None)
        with torch.no_grad():
            after = model(images)
        observed["frozen_forward_after_step_exact_equal"] = torch.equal(actual, after)
        require(observed["frozen_forward_after_step_exact_equal"], "frozen forward changed")
        observed["synthetic_loss"] = float(loss.detach())
        observed["scope"] = "Two expert creations; one synthetic SGD update on expert 1; no full learner training/router/reload"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key in ("original_root", "native_root", "work_root", "output"):
        setattr(args, key, getattr(args, key).resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive output reservation prevents accidental replacement of evidence.
    with args.output.open("x") as stream:
        report = {"ok": False, "kind": "synthetic_gpu_implementation_diagnostic", "argv": sys.argv,
                  "started_at": time.time(), "checks": {}, "source": {},
                  "not_exercised": ["full training", "dataset accuracy", "router fitting", "checkpoint reload"],
                  "job_id": os.environ.get("SLURM_JOB_ID")}
        before = {}
        try:
            require(bool(os.environ.get("SLURM_JOB_ID")), "must run in a SLURM allocation")
            require(args.original_root != args.native_root, "original and patched roots must differ")
            sys.dont_write_bytecode = True
            os.environ.update(HF_HOME=str(args.work_root / "hf_cache"),
                              TORCH_HOME=str(args.work_root / "torch_cache"),
                              HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                              SEMA_DATA_ROOT=str(args.work_root / "data/sema"))
            # HF offline mode does not cover timm's URL fallback. Reject network
            # connects rather than silently downloading missing prepared assets.
            def offline_guard(event, arguments):
                if event == "socket.connect":
                    raise RuntimeError("network disabled in prepared-asset diagnostic")
            sys.addaudithook(offline_guard)
            import torch
            import timm
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one allocated CUDA GPU required")
            require(torch.__version__.split("+")[0] == "2.0.0" and timm.__version__ == "0.9.8", "wrong SEMA runtime versions")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            report["runtime"] = {"python": sys.version, "torch": torch.__version__, "timm": timm.__version__,
                                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                                 "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "tf32": False}
            before = {"original": inventory(args.original_root), "native": inventory(args.native_root)}
            source_gate(args, report["source"])
            checks = [("ft_forward", lambda item: check_adapters(args, item)),
                      ("four_seen_classes", lambda item: check_topk(args, item))]
            checks.extend((name, functools.partial(check_ours, args, name)) for name in MODELS)
            for name, execute in checks:
                observed = report["checks"][name] = {"ok": False}
                try:
                    execute(observed)
                    observed["ok"] = True
                except Exception as error:
                    observed["error"] = {"type": type(error).__name__, "message": str(error),
                                         "traceback": traceback.format_exc()}
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
            report["ok"] = all(item["ok"] for item in report["checks"].values())
        except Exception as error:
            report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        finally:
            if before:
                try:
                    report["source_unchanged"] = {"original": inventory(args.original_root) == before["original"],
                                                  "native": inventory(args.native_root) == before["native"]}
                    report["ok"] = report["ok"] and all(report["source_unchanged"].values())
                except Exception:
                    report["ok"] = False
                    report["source_recheck_error"] = traceback.format_exc()
            report["ended_at"] = time.time()
            json.dump(json_evidence(report), stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"ok": report["ok"], "output": str(args.output)}), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
