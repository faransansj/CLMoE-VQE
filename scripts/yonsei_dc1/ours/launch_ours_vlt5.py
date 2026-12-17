#!/usr/bin/env python3
"""Launch one A worker with the dataset's existing certified interpreter."""
import argparse
import json
import os
from pathlib import Path
import sys


ENTRIES = {"train": "run_ours_vlt5.py", "reload": "reload_ours_vlt5.py",
           "eval": "evaluate_ours_bank.py"}
ENVIRONMENTS = {"vqav2": "venv-native", "nextqa": "venv-nextqa-20261104"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--entry", choices=ENTRIES, required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    arguments = options.arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    worker_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    worker_parser.add_argument("--readiness", type=Path, required=True)
    worker_options, _ = worker_parser.parse_known_args(arguments)
    with worker_options.readiness.open() as handle:
        dataset = json.load(handle)["dataset"]
    if dataset not in ENVIRONMENTS:
        raise ValueError("Unsupported readiness dataset: " + str(dataset))
    python = options.runtime_root.resolve(strict=True) / ENVIRONMENTS[dataset] / "bin/python"
    if not python.is_file():
        raise FileNotFoundError("Missing certified runtime: " + str(python))
    entry = Path(__file__).resolve().with_name(ENTRIES[options.entry])
    print(f"OURS_RUNTIME dataset={dataset} python={python}", file=sys.stderr, flush=True)
    os.execv(str(python), [str(python), "-B", "-m", "torch.distributed.run", "--standalone",
                          "--nnodes=1", "--nproc_per_node=1", "--", str(entry), *arguments])


if __name__ == "__main__":
    main()
