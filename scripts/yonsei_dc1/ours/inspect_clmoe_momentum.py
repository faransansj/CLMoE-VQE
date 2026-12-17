#!/usr/bin/env python3
"""Compare native CL-MoE raw/merged adapters without changing momentum semantics."""

import argparse
import json
from pathlib import Path

import torch


def adapter_path(path: Path) -> Path:
    """Accept a native weight file, adapter directory, or task directory."""
    path = path.expanduser().resolve(strict=True)
    if path.is_file():
        return path
    candidates = [
        path / "adapter_model.bin",
        path / "llava-1.5-7b-lora" / "adapter_model.bin",
    ]
    matches = [candidate for candidate in candidates if candidate.is_file()]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one native adapter_model.bin under {path}; "
            f"found {matches}. Pass the weight file explicitly."
        )
    return matches[0]


def load_adapter(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Expected a nonempty native state dictionary: {path}")
    for key, tensor in state.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Non-tensor or invalid key in {path}: {key!r}")
        if tensor.layout != torch.strided:
            raise ValueError(f"Expected a dense tensor in {path}: {key}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite tensor in {path}: {key}")
    if not any(tensor.numel() for tensor in state.values()):
        raise ValueError(f"Adapter has no tensor elements: {path}")
    return state


def compare(raw_path: Path, merged_path: Path) -> dict:
    raw = load_adapter(raw_path)
    merged = load_adapter(merged_path)
    if raw.keys() != merged.keys():
        raise ValueError(
            "Adapter key mismatch: "
            f"missing_from_merged={sorted(raw.keys() - merged.keys())}, "
            f"extra_in_merged={sorted(merged.keys() - raw.keys())}"
        )
    changed = []
    total_elements = 0
    changed_elements = 0
    for key in sorted(raw):
        before, after = raw[key], merged[key]
        if before.shape != after.shape:
            raise ValueError(
                f"Shape mismatch for {key}: {tuple(before.shape)} != {tuple(after.shape)}"
            )
        if before.dtype != after.dtype:
            raise ValueError(f"Dtype mismatch for {key}: {before.dtype} != {after.dtype}")
        total_elements += before.numel()
        if torch.equal(before, after):
            continue
        count = int(torch.count_nonzero(before != after).item())
        changed_elements += count
        dtype = torch.complex128 if before.is_complex() else torch.float64
        before64, after64 = before.to(dtype), after.to(dtype)
        delta = after64 - before64
        changed.append({
            "key": key,
            "shape": list(before.shape),
            "dtype": str(before.dtype),
            "changed_elements": count,
            "raw_l2_norm": float(torch.linalg.vector_norm(before64.reshape(-1)).item()),
            "merged_l2_norm": float(torch.linalg.vector_norm(after64.reshape(-1)).item()),
            "delta_l2_norm": float(torch.linalg.vector_norm(delta.reshape(-1)).item()),
            "max_abs_delta": float(delta.abs().max().item()),
        })
    return {
        "raw": str(raw_path),
        "merged": str(merged_path),
        "key_shape_dtype_identity": True,
        "tensor_count": len(raw),
        "element_count": total_elements,
        "changed_tensor_count": len(changed),
        "unchanged_tensor_count": len(raw) - len(changed),
        "changed_element_count": changed_elements,
        "changed_keys": [entry["key"] for entry in changed],
        "changed_tensors": changed,
        "momentum_noop": len(changed) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_path, merged_path = adapter_path(args.raw), adapter_path(args.merged)
    if raw_path.samefile(merged_path):
        raise ValueError("Raw and merged must be distinct checkpoint files")
    output = args.output.expanduser().resolve()
    if output in {raw_path, merged_path} or (
        output.exists() and (output.samefile(raw_path) or output.samefile(merged_path))
    ):
        raise ValueError("Output must not overwrite an input checkpoint")
    report = compare(raw_path, merged_path)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
