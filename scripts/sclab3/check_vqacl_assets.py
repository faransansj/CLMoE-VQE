#!/usr/bin/env python3
"""Check the unfiltered VQACL VQAv2 stream against QUAD's asset lookups."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import h5py

TASKS = (
    "recognition", "location", "judge", "commonsense", "count",
    "action", "color", "type", "subcategory", "causal",
)
ERRORS = (
    "missing_img", "missing_qmap", "missing_cmap", "missing_meta",
    "wrong_meta_img", "missing_annotation", "wrong_annotation_img",
    "unsupported_source", "bad_h5", "empty_partition",
)


def load(path):
    with path.open() as stream:
        return json.load(stream)


def check(root):
    qmap = load(root / "QuesId_task_map.json")
    cmap = load(root / "ImgId_cate_map.json")
    annotations = {}
    for source in ("train2014", "val2014"):
        path = root / "vqa" / ("v2_mscoco_" + source + "_annotations.json")
        data = load(path)
        annotations.update({str(d["question_id"]): d["image_id"]
                            for d in data["annotations"]})
        del data
    rows = []
    totals = Counter()
    with ExitStack() as stack:
        files = {}
        keys = {}
        checked = {}
        for source in ("train2014", "val2014"):
            path = root / "COCO/features" / (source + "_obj36.h5")
            files[source] = stack.enter_context(h5py.File(path, "r"))
            keys[source] = set(files[source].keys())
            print("H5_KEYS", source, len(keys[source]), flush=True)
        print("split task n " + " ".join(ERRORS), flush=True)
        for split in ("train", "val", "test"):
            data = load(root / "vqa" / ("karpathy_" + split + ".json"))
            metadata = {str(d["question_id"]): d["img_id"] for d in data}
            del data
            for task in TASKS:
                name = "karpathy_" + split + "_q_" + task + ".json"
                data = load(root / "vqa/Partition_Q" / name)
                counts = Counter({key: 0 for key in ERRORS})
                counts["empty_partition"] = int(not data)
                samples = {}
                for datum in data:
                    qid = str(datum["question_id"])
                    img = datum["img_id"]
                    failures = []
                    if qid not in qmap:
                        failures.append("missing_qmap")
                    if img not in cmap:
                        failures.append("missing_cmap")
                    if qid not in metadata:
                        failures.append("missing_meta")
                    elif metadata[qid] != img:
                        failures.append("wrong_meta_img")
                    if qid not in annotations:
                        failures.append("missing_annotation")
                    elif int(annotations[qid]) != int(img.rsplit("_", 1)[-1]):
                        failures.append("wrong_annotation_img")
                    source = next((s for s in files if s in img), None)
                    if source is None:
                        failures.append("unsupported_source")
                    elif img not in keys[source]:
                        failures.append("missing_img")
                    else:
                        cache_key = (source, img)
                        if cache_key not in checked:
                            group = files[source][img]
                            valid = all(k in group for k in
                                        ("features", "boxes", "img_h", "img_w"))
                            if valid:
                                valid = (group["features"].shape == (36, 2048)
                                         and group["boxes"].shape == (36, 4))
                            checked[cache_key] = valid
                        if not checked[cache_key]:
                            failures.append("bad_h5")
                    for key in failures:
                        counts[key] += 1
                        examples = samples.setdefault(key, [])
                        if len(examples) < 3:
                            examples.append({"question_id": qid, "img_id": img})
                row = {"split": split, "task": "q_" + task, "n": len(data),
                       **counts, "examples": samples}
                rows.append(row)
                totals.update(counts)
                totals["n"] += len(data)
                print(split, "q_" + task, len(data),
                      *(counts[key] for key in ERRORS), flush=True)
                if samples:
                    print("ERROR_EXAMPLES", json.dumps(samples), flush=True)
    passed = all(totals[key] == 0 for key in ERRORS)
    print("TOTAL", dict(totals), flush=True)
    print("S06_DATA_CHECK_" + ("PASS" if passed else "FAIL"), flush=True)
    return {"datasets": str(root.resolve()), "rows": rows,
            "totals": dict(totals), "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Reserve the output before the potentially long scan; never overwrite a report.
    with args.output.open("x") as stream:
        result = check(args.datasets)
        json.dump(result, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 4)


if __name__ == "__main__":
    main()
