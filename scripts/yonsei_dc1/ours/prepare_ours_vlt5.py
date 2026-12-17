#!/usr/bin/env python3
"""Copy authenticated public sources into a new, non-overwriting campaign root."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from ours_protocol import authenticate_scot, file_hashes, require, sha256


def prepare(root, repo, base_path):
    native = authenticate_scot(base_path, "public")
    dataset = native["dataset"]
    destination = root / "sources" / dataset
    require(not destination.exists(), "Refusing to overwrite source: " + str(destination))
    shutil.copytree(native["sources"]["public"]["code"], destination, symlinks=True)
    shutil.copytree(repo / "ours_core", destination / "ours_core",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for subdir, target in (("src", "src"), ("nextqa", "nextqa")):
        for source in (repo / "ours_vlt5" / subdir).glob("*.py"):
            shutil.copyfile(source, destination / "VL-T5" / target / source.name)
    require((destination / "VL-T5/src/vqacl_ours.py").is_file(), "Missing ours VQA trainer")
    require((destination / "VL-T5/nextqa/nextqa_ours.py").is_file(), "Missing ours NExT-QA trainer")
    ready = dict(native)
    ready.update(kind="ours-vlt5-readiness", base_readiness=str(base_path.resolve()),
                 base_readiness_sha256=sha256(base_path), code=str(destination.resolve()),
                 files_sha256=file_hashes(destination), prepared_at=time.time(),
                 native_source_sha256=native["sources"]["public"]["files_sha256"])
    path = root / ("readiness-" + dataset + ".json")
    with path.open("x") as handle:
        json.dump(ready, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--vqav2-readiness", type=Path, required=True)
    parser.add_argument("--nextqa-readiness", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID"), "Preparation requires a CPU sbatch allocation")
    args.root.mkdir(parents=True, exist_ok=False)
    for base_path in (args.vqav2_readiness, args.nextqa_readiness):
        print(prepare(args.root, args.repo, base_path), flush=True)
    # Refresh every newly created file and symlink without touching read-only
    # dataset/model targets shared with the existing SCoT campaign.
    for path in [args.root, *args.root.rglob("*")]:
        os.utime(path, None, follow_symlinks=False)
    print("OURS_PREPARE_PASS", flush=True)


if __name__ == "__main__":
    main()
