#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge reconstructed weights into original HF safetensors and export a HF-format directory"
    )
    p.add_argument("--base-model-dir", required=True, help="Original HF model directory (contains model.safetensors)")
    p.add_argument("--reconstructed-npz", required=True, help="Path to reconstructed_weights.npz")
    p.add_argument("--output-dir", required=True, help="Output HF model directory")
    p.add_argument("--base-model-file", default="model.safetensors", help="Base model weights filename")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_model_dir)
    output_dir = Path(args.output_dir)
    base_model_path = base_dir / args.base_model_file
    reconstructed_path = Path(args.reconstructed_npz)

    if not base_model_path.exists():
        raise FileNotFoundError(f"Base model weights not found: {base_model_path}")
    if not reconstructed_path.exists():
        raise FileNotFoundError(f"Reconstructed npz not found: {reconstructed_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy all HF assets except original model weights; we'll write new model.safetensors.
    for src in base_dir.iterdir():
        dst = output_dir / src.name
        if src.name == args.base_model_file:
            continue
        if src.is_file():
            shutil.copy2(src, dst)
        elif src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    state_dict = load_file(str(base_model_path), device="cpu")
    reconstructed = np.load(reconstructed_path)

    replaced = 0
    skipped = []

    for key in reconstructed.files:
        if key not in state_dict:
            skipped.append({"key": key, "reason": "missing_in_base_model"})
            continue

        target = state_dict[key]
        arr = reconstructed[key]
        if arr.shape != tuple(target.shape):
            skipped.append(
                {
                    "key": key,
                    "reason": "shape_mismatch",
                    "reconstructed_shape": list(arr.shape),
                    "target_shape": list(target.shape),
                }
            )
            continue

        repl = torch.from_numpy(arr).to(dtype=target.dtype)
        state_dict[key] = repl
        replaced += 1

    out_model_path = output_dir / "model.safetensors"
    save_file(state_dict, str(out_model_path))

    report = {
        "base_model": str(base_model_path),
        "reconstructed_npz": str(reconstructed_path),
        "output_model": str(out_model_path),
        "total_base_keys": len(state_dict),
        "requested_reconstructed_keys": len(reconstructed.files),
        "replaced_keys": replaced,
        "skipped_count": len(skipped),
        "skipped": skipped,
    }

    (output_dir / "reconstruction_export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Exported HF model to: {output_dir}")
    print(f"Replaced keys: {replaced}")
    print(f"Skipped keys: {len(skipped)}")


if __name__ == "__main__":
    main()
