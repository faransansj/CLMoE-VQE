"""Offline DC1 standard inputs for the CPU router gate (one dataset per process)."""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[2]
# Public, full extended-readiness receipts archived under artifacts/yonsei-dc1/scot-remaining.
READINESS_SHA256 = {
    "nextqa": "fe88b978193e6e9a01320c58d62e7f6e842eb1c19221f388771ba2cc0c553ed4",
    "vqav2": "e7990e2138490c25171cf3bcf632f20845984348ab5be522c86ae0c896cb3cc4",
}


def add_arguments(parser):
    parser.add_argument("--readiness", type=Path, required=True,
                        help="DC full SCoT readiness.json, or ours readiness pointing to it")
    parser.add_argument("--native-root", type=Path,
                        help="Relocated pinned public tree with datasets/ and models/t5-base/; "
                             "defaults to the authenticated DC path")


def _readiness(path, dataset):
    expected = READINESS_SHA256[dataset]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        pointer = json.loads(raw)
        if (pointer.get("kind") != "ours-vlt5-readiness" or pointer.get("dataset") != dataset
                or pointer.get("base_readiness_sha256") != expected):
            raise ValueError(f"{path}: not the pinned {dataset} standard readiness")
        # The campaign wrapper is only a pointer; never take paths, selections or hashes from it.
        path = Path(pointer["base_readiness"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{path}: pinned base readiness SHA-256 mismatch")
    return path.resolve(), json.loads(raw)


def _verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}")


def _authenticate(root, ready, native_dir, data_module, model_module, question_module):
    """Verify the logical paths actually opened, including both HDF5 files, not archive mtimes."""
    source = ready["sources"]["public"]["files_sha256"]
    names = [f"{native_dir}/{mod}.py" for mod in
             (data_module, model_module, "modeling_t5_our", "param", "trainer_base", "utils", "tokenization")]
    names.append(f"{question_module}.py")
    nextqa = ready["dataset"] == "nextqa"
    if nextqa:
        names.append(f"{native_dir}/stopwords.txt")
    for name in names:
        _verify(root / name, source[name])

    backbone = root / "models/t5-base"
    model_hashes = ready["model_files_sha256"]
    # Transformers preferentially loads e.g. tokenizer.json or model.safetensors when present.
    if {p.name for p in backbone.iterdir() if p.is_file()} != set(model_hashes):
        raise ValueError(f"{backbone}: unexpected backbone/tokenizer inventory")
    for name, digest in model_hashes.items():
        _verify(backbone / name, digest)

    assets = {p.split("/datasets/", 1)[1]: record for p, record in ready["inputs"].items()
              if "/datasets/" in p}
    if nextqa:
        needed = [f"nextqa/vid_feat/app_mot_{s}.h5" for s in ("train", "val")]
    else:
        needed = ["ImgId_cate_map.json", "QuesId_task_map.json",
                  "COCO/features/train2014_obj36.h5", "COCO/features/val2014_obj36.h5"]
    for split in ("train", "val"):
        for task in ready["tasks"]:
            needed.append(f"nextqa/Partition_Q/{split}_{task}.csv" if nextqa else
                          f"vqa/Partition_Q/karpathy_{split}_{task}.json")
    for name in needed:
        path = root / "datasets" / name
        if path.stat().st_size != assets[name]["size"]:
            raise ValueError(f"{path}: input size differs from DC readiness")
        _verify(path, assets[name]["sha256"])
    return {name: source[name] for name in names}, {name: assets[name]["sha256"] for name in needed}


def _datasets(data, args, ready, nextqa):
    tasks = ready["tasks"]
    cates = range(1, 81) if nextqa else range(80)
    shared = {}
    result = {}
    for task in tasks:
        pair = []
        for split in ("train", "val"):
            if nextqa and split in shared:
                # Native __init__ eagerly loads the SAME entire video HDF5 for each task.
                # Only .data and .cate_set vary between tasks in a split. Keep its native
                # __getitem__, tokenizer, motion-feature views, and collate_fn unchanged.
                ds = copy.copy(shared[split])
                frame = data.load_file(data.NEXTQA_ROOT / "Partition_Q" / f"{split}_{task}.csv")
                ds.data = [row for _, row in frame.iterrows() if int(row["bigCate"]) in cates]
                ds.cate_set = {row["bigCate"] for row in ds.data}
            else:
                positional = (split, []) if nextqa else (tasks, [], f"karpathy_{split}")
                ds = data.VQAFineTuneDataset(*positional, args=args, task=task, mode=split,
                                             cates=cates, topk=-1, verbose=False)
                if nextqa:
                    shared[split] = ds
            # Preserve native integer IDs on VQAv2 and repeated training IDs on NExT-QA.
            ids = ([f"{r['video']}_{r['qid']}" for r in ds.data] if nextqa else
                   [r["question_id"] for r in ds.data])
            digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if ready["selection"][split][task]["all"] != {"count": len(ids), "ids_sha256": digest}:
                raise ValueError(f"{split}/{task}: native question IDs differ from full DC selection")
            pair.append(ds)
        result[task] = tuple(pair)
    return result


def load(args):
    """Return (frozen W0, inactive bank, native router_features, ordered train/val pairs)."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="offline",
                      TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    if torch.cuda.is_initialized() or torch.cuda.device_count() != 0:
        raise RuntimeError("The router gate requires a fresh CPU-only process")
    if torch.__version__.split("+")[0] != "2.2.2" or transformers.__version__ != "4.30.2":
        raise RuntimeError("Use the DC torch 2.2.2 / transformers 4.30.2 environment")

    path, ready = _readiness(args.readiness, args.dataset)
    root = Path(args.native_root or ready["sources"]["public"]["code"]).resolve(strict=True)
    nextqa = args.dataset == "nextqa"
    native_dir = "VL-T5/nextqa" if nextqa else "VL-T5/src"
    data_module = "nextqa_data" if nextqa else "vqa_data_memory"
    model_module = "vqa_model_nextqa" if nextqa else "vqa_model"
    question_module = "Question_type_nextqa" if nextqa else "Question_type"
    source_hashes, input_hashes = _authenticate(root, ready, native_dir, data_module, model_module, question_module)

    if any(name in sys.modules for name in ("trainer_base", "modeling_t5_our", "tokenization", "param",
                                            data_module, model_module, question_module, "utils")):
        raise RuntimeError("Native modules already loaded; run each dataset in a fresh process")
    sys.path.insert(0, str(REPO))
    from ours_vlt5.src.ours_vlt5 import attach_ours, router_features
    sys.path[:0] = [str(root / native_dir), str(root)]
    cwd, argv = Path.cwd(), sys.argv
    try:
        # VQA's Question_type reads ./datasets at import time. Restore cwd so relative gate
        # output paths still point at the caller's directory. No test loader/scorer is needed.
        os.chdir(root)
        data = importlib.import_module(data_module)
        model_class = importlib.import_module(model_module).VLT5VQA
        from param import parse_args
        from trainer_base import TrainerBase
        sys.argv = [argv[0]]
        native = parse_args(backbone=str(root / "models/t5-base"), gpu="cpu", seed=10 if nextqa else 66666)
    finally:
        os.chdir(cwd)
        sys.argv = argv

    # Same public Trainer initializer through resize_token_embeddings. Neither standard arm
    # specifies --load or --from_scratch. Skip the training, scorer, and distributed setup.
    base = TrainerBase(native, train=False)
    config = base.create_config()
    tokenizer = base.create_tokenizer()
    model = base.create_model(model_class, config)
    model.resize_token_embeddings(tokenizer.vocab_size)
    model.tokenizer = tokenizer
    bank = attach_ours(model)
    bank.set_active(None)
    datasets = _datasets(data, native, ready, nextqa)
    args.gate_provenance = {
        "readiness": str(path), "readiness_sha256": READINESS_SHA256[args.dataset],
        "native_root": str(root), "native_files_sha256": source_hashes,
        "model_files_sha256": ready["model_files_sha256"], "input_files_sha256": input_hashes,
        "selection": {s: {t: ready["selection"][s][t]["all"] for t in ready["tasks"]}
                      for s in ("train", "val")},
        "torch": str(torch.__version__), "transformers": transformers.__version__,
    }
    return model, bank, router_features, datasets
