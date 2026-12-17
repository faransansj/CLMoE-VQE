#!/usr/bin/env python3
"""Offline CPU contract check against real pinned native VLT5 implementations.

Example: python check_ours_vlt5.py --source /path/to/public
Use --protocol nextqa for the separately prepared NExT-QA source. No pretrained
model/tokenizer is downloaded; a local WordLevel vocabulary decodes real native
generation. The strict checkpoint/token comparison runs in a fresh process.
"""
import argparse
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, T5Config

from ours_core.router import RidgeRouter


def load_modules(source, protocol):
    folder = "nextqa" if protocol == "nextqa" else "src"
    source = Path(source).resolve()
    candidates = (source / "VL-T5" / folder, source / folder, source)
    native = next((candidate for candidate in candidates if (candidate / "modeling_t5_our.py").is_file()), None)
    if native is None:
        raise FileNotFoundError(f"native {folder}/modeling_t5_our.py not found under {source}")
    sys.path.insert(0, str(native))
    model_module = importlib.import_module("vqa_model_nextqa" if protocol == "nextqa" else "vqa_model")
    adapter_path = REPO / "ours_vlt5" / folder / "ours_vlt5.py"
    spec = importlib.util.spec_from_file_location("_checked_ours_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return model_module.VLT5VQA, adapter


def tiny_config():
    return T5Config(vocab_size=96, d_model=64, d_ff=128, d_kv=16,
                    num_layers=2, num_decoder_layers=2, num_heads=4,
                    dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0,
                    eos_token_id=1, feat_dim=2048, pos_dim=4, n_images=2,
                    use_vis_order_embedding=True, use_vis_layer_norm=True,
                    individual_vis_layer_norm=False, classifier=False)


def tokenizer():
    vocabulary = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    vocabulary.update({f"token_{index}": index for index in range(3, 96)})
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<unk>")),
                                  pad_token="<pad>", eos_token="</s>", unk_token="<unk>")


def make_batch(protocol):
    count = 16 if protocol == "nextqa" else 36
    return {"input_ids": torch.tensor([[3, 4, 1, 0], [5, 6, 7, 1], [8, 9, 1, 0], [10, 11, 12, 1]]),
            "vis_feats": torch.randn(4, count, 2048), "boxes": torch.rand(4, count, 4),
            "target_ids": torch.tensor([[13, 1, -100], [14, 15, 1], [16, 1, -100], [17, 18, 1]]),
            "cate_labels": torch.ones(4, 1), "ques_labels": torch.ones(4, 1),
            "scores": torch.ones(4), "question_ids": [101, 102, 103, 104],
            "sent": ["first", "second", "third", "fourth"], "metadata": "unsliced"}


def logits(model, batch):
    with torch.no_grad():
        return model(input_ids=batch["input_ids"], vis_inputs=(batch["vis_feats"], batch["boxes"]),
                     labels=batch["target_ids"], return_dict=True).logits


def train_step(model, bank, batch, task):
    model.eval()
    optimizer = torch.optim.SGD(bank.trainable_parameters(), lr=0.05)
    # Two updates exercise both initially-zero B and then A gradients.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = model.train_step(batch, task, 0.5, 0.5)["loss"]
        assert torch.isfinite(loss), "native training loss is nonfinite"
        loss.backward()
        optimizer.step()


def subset(batch, indices):
    result = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim and len(value) == 4:
            result[key] = value[indices]
        elif isinstance(value, list) and len(value) == 4:
            result[key] = [value[index] for index in indices]
        else:
            result[key] = value
    return result


def reload_check(args, model_class, adapter):
    fixture = torch.load(Path(args.reload_checkpoint) / "fixture.pth", map_location="cpu")
    stage = torch.load(Path(args.reload_checkpoint) / "ours_stage_01_task1.pth", map_location="cpu")
    model = model_class(T5Config.from_dict(fixture["config"]))
    model.load_state_dict(fixture["base"], strict=True)
    model.tokenizer = tokenizer()
    bank = adapter.attach_ours(model, allow_tiny=True)
    bank.load_bank_state_dict(stage["bank"], strict=True)
    router = RidgeRouter.from_state_dict(stage["router"], device="cpu")
    output = adapter.routed_test_step(model, bank, router, fixture["batch"], max_new_tokens=4, do_sample=False)
    assert torch.equal(output["token_ids"], fixture["tokens"]), "strict reload tokens differ"
    assert output["pred_ans"] == fixture["answers"], "strict reload answers differ"
    assert torch.equal(output["expert_ids"], fixture["experts"]), "strict reload routing differs"
    assert model.encoder.visual_embedding.obj_order_embedding is model.shared
    malformed = dict(stage["bank"])
    malformed["modules"] = dict(malformed["modules"])
    malformed["modules"].pop(next(iter(malformed["modules"])))
    try:
        bank.load_bank_state_dict(malformed, strict=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("strict bank load accepted a missing visual tensor")
    print("reload tokens equal (fresh process, strict bank and base load)")


def check(args, model_class, adapter):
    torch.manual_seed(9182)
    model = model_class(tiny_config()).eval()
    model.tokenizer = tokenizer()
    base_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    batch = make_batch(args.protocol)
    original = logits(model, batch)
    try:
        adapter.attach_ours(model)
    except RuntimeError:
        pass
    else:
        raise AssertionError("production attach silently accepted a tiny model")
    bank = adapter.attach_ours(model, allow_tiny=True)
    assert len(bank.projections) == 12, "two-layer model must have 12 q/v projections"
    bank.add_expert()
    assert torch.equal(original, logits(model, batch)), "first expert changes native output"
    assert model.encoder.visual_embedding.obj_order_embedding is model.shared
    assert not model.shared.weight.requires_grad
    print("first forward equals base (12 proportional targets; production gate enforced)")
    frozen_features = adapter.router_features(model, bank, batch)
    assert frozen_features.shape == (4, 2112)  # 2048 image + tiny d_model=64
    assert frozen_features.dtype == torch.float32 and not frozen_features.requires_grad
    train_step(model, bank, batch, 0)
    old = bank.bank_state_dict()
    bank.add_expert()
    for modules in bank.modules.values():
        for first, second in zip(modules[0].parameters(), modules[1].parameters()):
            assert torch.equal(first, second) and first.data_ptr() != second.data_ptr()
    train_step(model, bank, batch, 1)
    current = bank.bank_state_dict()
    for name, projection in bank.projections.items():
        for kind in ("A", "B"):
            assert torch.equal(old["projections"][name]["state"][kind + ".0"],
                               current["projections"][name]["state"][kind + ".0"])
            assert getattr(projection, kind)[0].grad is None
    for name, value in old["modules"].items():
        assert torch.equal(value, current["modules"][name]), f"old visual tensor changed: {name}"
    assert any(not torch.equal(current["modules"][key.replace(".0.", ".1.", 1)], value)
               for key, value in old["modules"].items()), "new visual expert never learned"
    assert torch.equal(frozen_features, adapter.router_features(model, bank, batch)), "frozen routing features changed"
    assert torch.equal(model.shared.weight, base_state["shared.weight"])
    assert model.shared.weight.grad is None and not model.shared.weight.requires_grad
    print("expert0 unchanged after task1 (LoRA, visual, shared embedding and frozen features)")

    # Wrap, but do not replace, native generation: observe the actual sub-batches
    # and verify every tensor/list field, then compare independent native output.
    chosen = torch.tensor([1, 0, 1, 0])
    native_test_step = model.test_step
    calls = []
    def observed_test_step(part, **kwargs):
        indices = [batch["question_ids"].index(qid) for qid in part["question_ids"]]
        assert indices == ([1, 3] if bank.active == 0 else [0, 2])
        expected = subset(batch, indices)
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(part[key], value), f"sub-batch tensor order: {key}"
            else:
                assert part[key] == value, f"sub-batch list order: {key}"
        output = native_test_step(part, **kwargs)
        calls.append((indices, output))
        return output
    model.test_step = observed_test_step
    try:
        grouped = adapter.routed_test_step(model, bank, None, batch, oracle_task=chosen,
                                          variant="oracle", max_new_tokens=4, do_sample=False)
    finally:
        del model.test_step
    assert len(calls) == 2 and torch.equal(grouped["expert_ids"], chosen)
    for indices, output in calls:
        for offset, index in enumerate(indices):
            assert grouped["pred_ans"][index] == output["pred_ans"][offset]
            assert torch.equal(grouped["token_ids"][index, :output["token_ids"].shape[1]], output["token_ids"][offset])
    print("grouped routing preserves tensor/list fields, answers and token order")

    router = RidgeRouter(2112, 2, modality_slices={"image": (0, 2048), "question": (2048, 2112)})
    router.observe(frozen_features[:2], 0, seed=7)
    router.observe(frozen_features[2:], 1, seed=8)
    router.fit(2, device="cpu")
    generated = adapter.routed_test_step(model, bank, router, batch, max_new_tokens=4, do_sample=False)
    with tempfile.TemporaryDirectory(prefix="ours-vlt5-cpu-") as directory:
        torch.save({"bank": bank.bank_state_dict(), "router": router.state_dict(),
                    "meta": {"idx": 1, "task_list": ["task0", "task1"], "mode": "expand",
                             "rank": 8, "alpha": 16, "feature_dim": 2112, "router_memory": 2, "seed": 9182}},
                   Path(directory) / "ours_stage_01_task1.pth")
        torch.save({"base": base_state, "config": model.config.to_dict(), "batch": batch,
                    "tokens": generated["token_ids"], "answers": generated["pred_ans"],
                    "experts": generated["expert_ids"]}, Path(directory) / "fixture.pth")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--source", args.source,
                        "--protocol", args.protocol, "--reload-checkpoint", directory], check=True)
    print("OURS_VLT5_CPU_PASS", args.protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--protocol", choices=("vqav2", "nextqa"), default="vqav2")
    parser.add_argument("--reload-checkpoint", help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model_class, adapter = load_modules(args.source, args.protocol)
    if args.reload_checkpoint:
        reload_check(args, model_class, adapter)
    else:
        check(args, model_class, adapter)


if __name__ == "__main__":
    main()
