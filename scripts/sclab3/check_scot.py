#!/usr/bin/env python3
"""CPU-only synthetic gate for the two explicitly labeled SCoT variants.

Usage: python check_scot.py --code /path/to/prepared/SCoT --variant public|paper
Requires Python 3.10, torch 2.2.2 / Transformers 4.30.2, numpy, tokenizers and
sentencepiece, plus models/t5-base with its local config and real tokenizer.
Never downloads weights, reads real datasets, starts CUDA, or writes in --code.
Trainer methods are compiled unchanged from their AST to avoid dataset imports
and the CUDA-only Trainer constructor. This is NOT a GPU/data/trainer smoke.
"""
import argparse
import ast
import contextlib
import copy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def native_methods(path, class_name, names, namespace):
    """Execute actual method bodies without importing unrelated module setup."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in owner.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name in names]
    require({node.name for node in methods} == set(names),
            "Missing native methods in {}".format(path))
    module = ast.Module(body=methods, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def close_state(torch, actual, expected, label):
    require(set(actual) == set(expected), label + ": state keys differ")
    for key in expected:
        require(torch.isfinite(actual[key]).all().item(), label + ": nonfinite " + key)
        require(torch.allclose(actual[key], expected[key], atol=2e-6, rtol=2e-5),
                label + ": numerical mismatch " + key)


def layer_id(name):
    match = re.search(r"(encoder|decoder)\.block\.(\d+)\.", name)
    return "{}_{}".format(*match.groups()) if match else "shared"


def public_linear(name):
    return (name.endswith(".weight") and not any(
        word in name for word in ("norm", "embed", "relative_attention_bias", "shared.weight")))


def reference_merge(torch, previous, current, variant):
    """Independent flattened, float64 reference; does not call native helpers."""
    expected = {}
    groups = {}
    for key in current:
        groups.setdefault(layer_id(key), []).append(key)
    for group, keys in groups.items():
        p = torch.cat([previous[key].double().flatten() for key in keys])
        t = torch.cat([current[key].double().flatten() for key in keys])
        pn, tn = p.norm().item(), t.norm().item()
        similarity = (p.dot(t).item() / (pn * tn + 1e-8)
                      if pn > 0 and tn > 0 else (1.0 if variant == "public" else 0.0))
        alpha = min(0.45, max(0.08, 0.08 + 0.37 * (similarity + 1.0) / 2.0))
        projected_keys = keys if variant == "paper" else [k for k in keys if public_linear(k)]
        coefficient = 0.0
        if similarity < 0 and projected_keys:
            pp = torch.cat([previous[k].double().flatten() for k in projected_keys])
            tt = torch.cat([current[k].double().flatten() for k in projected_keys])
            coefficient = tt.dot(pp).item() / (pp.dot(pp).item() + 1e-8)
        for key in keys:
            if variant == "public" and not public_linear(key):
                expected[key] = (previous[key] + current[key]) * 0.5
                continue
            weight = alpha
            if group.startswith("encoder_") and 8 <= int(group.split("_")[1]) <= 11:
                weight = min(weight, 0.08)
            if group.startswith("decoder_") and int(group.split("_")[1]) <= 3:
                if variant == "paper" or "EncDecAttention" in key:
                    weight = min(weight, 0.12)
            effective = current[key] - coefficient * previous[key]
            expected[key] = (1.0 - weight) * previous[key] + weight * effective
    return expected


def geometry_fixture(torch, scenario):
    keys = ["shared.weight", "lm_head.weight", "encoder.visual_embedding.feat_embedding.0.weight"]
    for side, depths in (("encoder", (0, 7, 8, 11, 12)), ("decoder", (0, 3, 4))):
        for depth in depths:
            root = "{}.block.{}.layer.0.".format(side, depth)
            keys.extend(root + suffix for suffix in (
                "SelfAttention.q.weight", "EncDecAttention.q.weight",
                "layer_norm.weight", "SelfAttention.relative_attention_bias.weight", "bias"))
    previous, current = {}, {}
    for index, key in enumerate(keys):
        p = torch.tensor([1.0 + index % 3, 2.0 + index % 2])
        if scenario == "aligned":
            t = p * 2.0
        elif scenario == "conflict":
            t = torch.tensor([-3.0 - index % 2, 0.5])
        elif scenario == "mixed":
            # Whole-layer sign differs from individual tensor signs.
            t = p * (3.0 if "norm" in key or key.endswith("bias") else -0.2)
        elif scenario == "zero_previous":
            t, p = p, torch.zeros_like(p)
        elif scenario == "zero_current":
            t = torch.zeros_like(p)
        elif scenario == "zero_both":
            p, t = torch.zeros_like(p), torch.zeros_like(p)
        else:
            raise ValueError(scenario)
        previous[key], current[key] = p, t
    return previous, current


def parameter_fixture(torch, state):
    """An actual nn.Module with named parameters, not a load_state_dict mock."""
    model = torch.nn.Module()
    for key, tensor in state.items():
        pieces = key.split(".")
        owner = model
        for part in pieces[:-1]:
            if part not in owner._modules:
                owner.add_module(part, torch.nn.Module())
            owner = owner._modules[part]
        owner.register_parameter(pieces[-1], torch.nn.Parameter(tensor.clone()))
    return model


def trainer_fixture(output, model):
    return SimpleNamespace(
        args=SimpleNamespace(output=str(output), now_train=True, distributed=False),
        model=model, verbose=True, coco_Ours=[], task_vectors=[], curr_tv=None,
        task_list=["stage{}".format(i) for i in range(10)],
        result_matrix={"stage0": {"stage0": 12.5}},
    )


def test_geometry(torch, tv_module, test_method, namespace, root, variant):
    TaskVector = tv_module.TaskVector
    scenarios = ("aligned", "conflict", "mixed", "zero_previous", "zero_current", "zero_both")
    for scenario in scenarios:
        directory = root / scenario
        directory.mkdir()
        previous, current = geometry_fixture(torch, scenario)
        base = {key: torch.full_like(value, 0.125) for key, value in previous.items()}
        anchor = directory / "initial_weights.pth"
        first = directory / "first.pth"
        second = directory / "second.pth"
        torch.save(base, anchor)
        torch.save({key: base[key] + value for key, value in previous.items()}, first)
        torch.save({key: base[key] + value for key, value in current.items()}, second)
        pvec = TaskVector(pretrained_checkpoint=str(anchor), finetuned_checkpoint=str(first))
        tvec = TaskVector(pretrained_checkpoint=str(anchor), finetuned_checkpoint=str(second))
        close_state(torch, pvec.vector, previous, scenario + " saved previous vector")
        close_state(torch, tvec.vector, current, scenario + " saved current vector")
        require(set(pvec.group_by_layer()) == {layer_id(k) for k in previous}, "Wrong layer grouping")
        expected = reference_merge(torch, previous, current, variant)
        # Exercise the public helper interface directly as well as the trainer's cosine.
        for group in pvec.group_by_layer():
            p_layer, t_layer = pvec.get_layer_vector(group), tvec.get_layer_vector(group)
            pnorm, tnorm = p_layer.norm().item(), t_layer.norm().item()
            similarity = (p_layer.dot(t_layer).item() / (pnorm * tnorm + 1e-8)
                          if pnorm and tnorm else (1.0 if variant == "public" else 0.0))
            actual = tv_module.consolidate_layer(p_layer, t_layer, group, similarity)
            close_state(torch, actual, {k: v for k, v in expected.items() if layer_id(k) == group},
                        scenario + " helper " + group)
        model = parameter_fixture(torch, base)
        trainer = trainer_fixture(directory, model)
        namespace["args"] = trainer.args
        trainer.task_vectors = [pvec]
        trainer.curr_tv = pvec
        test_method(trainer, "stage0", task_idx=0)
        close_state(torch, model.state_dict(), torch.load(first, map_location="cpu"),
                    scenario + " first-stage reconstruction")
        matrix_path = directory / "results_matrix.json"
        require(json.loads(matrix_path.read_text()) == trainer.result_matrix,
                "First-stage native result-matrix persistence failed")
        trainer.result_matrix["stage9"] = {"stage0": 7.25, "stage9": 20.0}
        trainer.curr_tv = tvec
        trainer.task_vectors.append(tvec)
        test_method(trainer, "stage9", task_idx=9)
        close_state(torch, trainer.m_prev.vector, expected, scenario + " trainer consolidation")
        reconstructed = {key: base[key] + value for key, value in expected.items()}
        close_state(torch, model.state_dict(), reconstructed, scenario + " reconstructed weights")
        require(json.loads(matrix_path.read_text()) == trainer.result_matrix,
                "Updated native result-matrix persistence failed")
        final_path = directory / "final_model_tv.pth"
        saved = torch.load(final_path, map_location="cpu")
        close_state(torch, saved, reconstructed, scenario + " final checkpoint")
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        trainer.args.now_train = False
        test_method(trainer, "stage9", task_idx=9)
        close_state(torch, model.state_dict(), saved, scenario + " run-local standalone reload")
        for defect in ("missing", "unexpected"):
            broken = dict(saved)
            if defect == "missing":
                del broken[next(iter(broken))]
            else:
                broken["unexpected.weight"] = torch.ones(1)
            torch.save(broken, final_path)
            try:
                test_method(trainer, "stage9", task_idx=9)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Standalone reload accepted {} state key".format(defect))
        torch.save(saved, final_path)
    # Native TaskVector intentionally restricts arithmetic to floating tensors.
    torch.save({"weight": torch.ones(2), "counter": torch.tensor(1)}, root / "integer-base.pth")
    torch.save({"weight": torch.full((2,), 3.0), "counter": torch.tensor(2)}, root / "integer-ft.pth")
    vector = TaskVector(str(root / "integer-base.pth"), str(root / "integer-ft.pth"))
    close_state(torch, vector.vector, {"weight": torch.full((2,), 2.0)}, "Floating-only checkpoint delta")
    return len(scenarios)


def test_micro_model(torch, source, root, test_method, namespace):
    from vqa_model import VLT5VQA

    methods = native_methods(source / "trainer_base.py", "TrainerBase",
                             ("create_config", "create_tokenizer"), {})
    options = SimpleNamespace(
        backbone="models/t5-base", tokenizer="models/t5-base", feat_dim=8, pos_dim=4,
        use_vision=True, use_vis_order_embedding=True, use_vis_layer_norm=True,
        individual_vis_layer_norm=True, share_vis_lang_layer_norm=False,
        dropout=0.0, losses="lm,obj,attr,feat", classifier=False,
        max_text_length=20, do_lower_case=False,
    )
    owner = SimpleNamespace(args=options)
    config = methods["create_config"](owner)
    tokenizer = methods["create_tokenizer"](owner, local_files_only=True)
    # Keep the real local vocabulary/vision settings but make transformer compute tiny.
    config.d_model, config.d_kv, config.d_ff = 16, 8, 32
    config.num_layers, config.num_decoder_layers, config.num_heads = 2, 2, 2
    model = VLT5VQA(config)
    model.resize_token_embeddings(tokenizer.vocab_size)
    model.tokenizer = tokenizer
    questions = tokenizer(["vqa: what color is the ball?", "vqa: how many cats?"],
                          padding=True, truncation=True, max_length=20, return_tensors="pt")["input_ids"]
    targets = tokenizer(["red", "two cats"], padding=True, return_tensors="pt")["input_ids"]
    targets[targets == tokenizer.pad_token_id] = -100
    batch = dict(
        input_ids=questions, target_ids=targets, vis_feats=torch.randn(2, 3, 8),
        boxes=torch.tensor([[[0.0, 1.0, 0.0, 1.0], [0.1, 0.7, 0.2, 0.8],
                             [0.2, 0.9, 0.1, 0.6]]] * 2),
        cate_labels=torch.eye(2), ques_labels=torch.eye(2), scores=torch.tensor([1.0, 0.6]),
    )
    directory = root / "micro-model"
    directory.mkdir()
    anchor = directory / "initial_weights.pth"
    torch.save(model.state_dict(), anchor)
    parameter = model.encoder.block[0].layer[0].SelfAttention.q.weight
    before = parameter.detach().clone()
    model.train()
    loss = model.train_step(batch, current_task_id=0, proto_alpha=0.5, proto_beta=0.5)["loss"]
    require(loss.ndim == 0 and torch.isfinite(loss).item(), "Nonfinite native train_step loss")
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    require(gradients and all(torch.isfinite(g).all().item() for g in gradients), "Invalid model gradients")
    require(any(g.abs().sum().item() > 0 for g in gradients), "All model gradients are zero")
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    require(not torch.equal(before, parameter), "Native model parameter was not updated")
    model.eval()
    prediction = model.test_step(batch, max_length=5, num_beams=1)
    require(len(prediction["pred_ans"]) == 2 and all(isinstance(s, str) for s in prediction["pred_ans"]),
            "Native generation/tokenizer decode failed")
    require(prediction["token_ids"].ndim == 2 and 1 <= prediction["token_ids"].shape[1] <= 5,
            "Invalid generation token shape")
    finetuned = directory / "finetuned.pth"
    torch.save(model.state_dict(), finetuned)
    TaskVector = namespace["TaskVector"]
    vector = TaskVector(str(anchor), str(finetuned))
    reconstructed = vector.apply_to(str(anchor))
    reloaded = VLT5VQA(copy.deepcopy(model.config))
    reloaded.load_state_dict(reconstructed, strict=True)
    reloaded.tokenizer = tokenizer
    reloaded.eval()
    # Trainer.test must read the final checkpoint of THIS temporary run.
    torch.save(reconstructed, directory / "final_model_tv.pth")
    trainer = trainer_fixture(directory, reloaded)
    trainer.args.now_train = False
    namespace["args"] = trainer.args
    test_method(trainer, "stage9", task_idx=9)
    with torch.no_grad():
        reference = model(input_ids=questions, vis_inputs=(batch["vis_feats"], batch["boxes"]), labels=targets).logits
        actual = reloaded(input_ids=questions, vis_inputs=(batch["vis_feats"], batch["boxes"]), labels=targets).logits
    require(torch.allclose(reference, actual, atol=2e-6, rtol=2e-5), "Reloaded micro-model logits differ")
    regenerated = reloaded.test_step(batch, max_length=5, num_beams=1)
    require(torch.equal(prediction["token_ids"], regenerated["token_ids"]), "Reloaded generation differs")
    require(all(p.device.type == "cpu" for p in reloaded.parameters()), "Model escaped CPU")
    return float(loss.detach()), tokenizer.vocab_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--variant", choices=("public", "paper"), required=True)
    cli = parser.parse_args()
    code = cli.code.resolve(strict=True)
    source = code / "VL-T5" / "src"
    require((code / "models" / "t5-base").is_dir(), "Missing local models/t5-base")
    os.environ.update(CUDA_VISIBLE_DEVICES="", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(code), str(source)]
    os.environ["PYTHONPATH"] = os.pathsep.join((str(code), str(source)))
    os.chdir(str(code))
    # All noisy native output is retained only in temporary storage, never stdout.
    with tempfile.TemporaryDirectory(prefix="scot-cpu-gate-") as temporary:
        root = Path(temporary)
        with (root / "native-output.log").open("w+") as capture:
            try:
                with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
                    import torch
                    import task_vector
                    torch.set_num_threads(1)
                    torch.manual_seed(7)
                    namespace = dict(torch=torch, os=os, json=json,
                                     TaskVector=task_vector.TaskVector,
                                     consolidate_layer=task_vector.consolidate_layer)
                    test_method = native_methods(source / "vqacl_tv.py", "Trainer", ("test",), namespace)["test"]
                    count = test_geometry(torch, task_vector, test_method, namespace, root, cli.variant)
                    loss, vocabulary = test_micro_model(torch, source, root, test_method, namespace)
                    require(not torch.cuda.is_initialized(), "CUDA was initialized by the gate")
            except Exception:
                capture.flush()
                capture.seek(max(0, capture.tell() - 6000))
                print("Native output tail (failure context only):", file=sys.stderr)
                print(capture.read(), file=sys.stderr)
                raise
    print("PASS SCoT {} CPU synthetic gate".format(cli.variant))
    print("geometry: {} cases; saved task vectors, depth/nonlinear/zero-norm behavior, reconstruction".format(count))
    print("checkpoint: run-local native Trainer.test reload; missing/unexpected keys rejected")
    print("matrix: native per-stage JSON persistence of synthetic entries (no scorer exercised)")
    print("model: native VLT5VQA loss={:.6f}; finite backward/update/generation; strict reload; local vocabulary={}".format(loss, vocabulary))
    print("LIMITS: no full Trainer import/init, pretrained-weight load, real data/scorer, replay, AMP, CUDA/DDP, or GPU training smoke")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("FAIL SCoT CPU gate: {}: {}".format(type(error).__name__, error), file=sys.stderr)
        sys.exit(1)
