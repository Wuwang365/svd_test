#!/usr/bin/env python3
"""SVD-LLM low-rank decomposition (compression-only) implementation.

This script reads model weights from environment variables, performs
truncation-aware whitening + SVD decomposition, and writes:
1) low-rank factors
2) reconstructed weights from those factors

Usage example:
  python svd_llm_decompose.py --ratio 0.25 --weights-env LLM_WEIGHTS
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np


def _is_number_list(value: Any) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    if not value:
        return False
    first = value[0]
    if isinstance(first, (list, tuple)):
        return all(isinstance(x, (list, tuple)) for x in value)
    return all(isinstance(x, (int, float)) for x in value)


def _to_numpy(v: Any) -> np.ndarray:
    if isinstance(v, np.ndarray):
        arr = v
    else:
        arr = np.array(v)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Only 2D weights are supported, got shape={arr.shape}")
    return arr.astype(np.float64, copy=False)


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: _to_numpy(data[k]) for k in data.files}


def _load_json(path: Path) -> Dict[str, np.ndarray]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON weight file must be a dict of {name: matrix}")
    out: Dict[str, np.ndarray] = {}
    for k, v in obj.items():
        out[str(k)] = _to_numpy(v)
    return out


def _load_npy(path: Path) -> Dict[str, np.ndarray]:
    arr = np.load(path, allow_pickle=False)
    return {path.stem: _to_numpy(arr)}


def _load_torch(path: Path) -> Dict[str, np.ndarray]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Loading .pt/.pth/.bin requires torch. Please install torch or use npz/json."
        ) from exc

    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError("Torch file must contain a dict-like state_dict")

    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if hasattr(v, "detach"):
            arr = v.detach().cpu().numpy()
        else:
            arr = np.array(v)
        if arr.ndim == 2:
            out[str(k)] = arr.astype(np.float64, copy=False)
    if not out:
        raise ValueError("No 2D weight matrix found in torch checkpoint")
    return out


def _load_safetensors(path: Path) -> Dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file as np_load_file

        raw = np_load_file(str(path))
        out: Dict[str, np.ndarray] = {}
        for k, v in raw.items():
            if v.ndim == 2:
                out[str(k)] = v.astype(np.float64, copy=False)
        if out:
            return out
    except Exception:
        # Some checkpoints (e.g. bfloat16) are not supported by safetensors.numpy.
        pass

    try:
        from safetensors.torch import load_file as torch_load_file
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Loading .safetensors requires safetensors (and for bf16 checkpoints, torch support)."
        ) from exc

    raw_t = torch_load_file(str(path), device="cpu")
    out_t: Dict[str, np.ndarray] = {}
    for k, v in raw_t.items():
        if v.ndim == 2:
            out_t[str(k)] = v.detach().cpu().float().numpy().astype(np.float64, copy=False)
    if not out_t:
        raise ValueError("No 2D weight matrix found in safetensors file")
    return out_t


def load_weights_from_path(path: Path) -> Dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_npz(path)
    if suffix == ".npy":
        return _load_npy(path)
    if suffix == ".json":
        return _load_json(path)
    if suffix in {".pt", ".pth", ".bin"}:
        return _load_torch(path)
    if suffix == ".safetensors":
        return _load_safetensors(path)
    raise ValueError(f"Unsupported weight file format: {path}")


def _parse_json_env(value: str) -> Dict[str, np.ndarray] | None:
    value = value.strip()
    if not value or not (value.startswith("{") or value.startswith("[")):
        return None
    try:
        obj = json.loads(value)
    except json.JSONDecodeError:
        return None

    if isinstance(obj, dict):
        out: Dict[str, np.ndarray] = {}
        for k, v in obj.items():
            if _is_number_list(v):
                out[str(k)] = _to_numpy(v)
        return out if out else None

    if _is_number_list(obj):
        return {"weight": _to_numpy(obj)}
    return None


def load_weights_from_env(explicit_env: str | None = None) -> Tuple[Dict[str, np.ndarray], str]:
    candidates: Iterable[str]
    if explicit_env:
        candidates = [explicit_env]
    else:
        ordered = [
            "LLM_WEIGHTS",
            "MODEL_WEIGHTS",
            "WEIGHTS_PATH",
            "MODEL_PATH",
            "CHECKPOINT_PATH",
            "STATE_DICT_PATH",
        ]
        dynamic = [
            k
            for k in os.environ.keys()
            if any(token in k.upper() for token in ("WEIGHT", "CHECKPOINT", "STATE_DICT"))
        ]
        candidates = ordered + [k for k in dynamic if k not in ordered]

    for key in candidates:
        value = os.environ.get(key)
        if not value:
            continue

        path = Path(value)
        if path.exists() and path.is_file():
            return load_weights_from_path(path), f"env:{key}=>{path}"

        parsed = _parse_json_env(value)
        if parsed:
            return parsed, f"env:{key}(json)"

    raise RuntimeError(
        "No valid weights found in environment variables. "
        "Please set an env var (e.g. LLM_WEIGHTS) to a weight file path (.npz/.npy/.json/.pt/.pth/.bin/.safetensors) "
        "or JSON weight content."
    )


def load_activations_from_env(explicit_env: str | None = None) -> Dict[str, np.ndarray]:
    keys = [explicit_env] if explicit_env else ["LLM_ACTIVATIONS", "ACTIVATIONS_PATH", "CALIB_ACTIVATIONS"]
    for key in keys:
        if not key:
            continue
        value = os.environ.get(key)
        if not value:
            continue
        path = Path(value)
        if path.exists() and path.is_file():
            return load_weights_from_path(path)
        parsed = _parse_json_env(value)
        if parsed:
            return parsed
    return {}


def compute_whitening(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xx_t = x @ x.T
    xx_t = xx_t + eps * np.eye(xx_t.shape[0], dtype=xx_t.dtype)
    return np.linalg.cholesky(xx_t)


def choose_rank(
    singular_values: np.ndarray,
    out_dim: int,
    in_dim: int,
    ratio: float,
    min_rank: int = 1,
) -> int:
    max_rank = singular_values.shape[0]
    if not (0 < ratio <= 1):
        raise ValueError("ratio must be in (0, 1]")
    rank = int((out_dim * in_dim * ratio) / (out_dim + in_dim))
    return max(min_rank, min(max_rank, rank))


def svd_llm_low_rank(
    weights: Dict[str, np.ndarray],
    activations: Dict[str, np.ndarray],
    ratio: float,
    eps: float,
    include_pattern: str | None,
    exclude_pattern: str | None,
    max_dim: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    low_rank: Dict[str, np.ndarray] = {}
    reconstructed: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Any] = {"processed": {}, "skipped": {}}

    include_re = re.compile(include_pattern) if include_pattern else None
    exclude_re = re.compile(exclude_pattern) if exclude_pattern else None

    for name, w_raw in weights.items():
        w = _to_numpy(w_raw)
        out_dim, in_dim = w.shape
        min_dim = min(out_dim, in_dim)

        if include_re and include_re.search(name) is None:
            metadata["skipped"][name] = {
                "shape": [int(out_dim), int(in_dim)],
                "reason": "name_not_included",
            }
            continue
        if exclude_re and exclude_re.search(name):
            metadata["skipped"][name] = {
                "shape": [int(out_dim), int(in_dim)],
                "reason": "name_excluded",
            }
            continue
        if min_dim > max_dim:
            metadata["skipped"][name] = {
                "shape": [int(out_dim), int(in_dim)],
                "reason": f"min_dim_exceeds_max_dim({max_dim})",
            }
            continue

        x = activations.get(name)
        if x is None:
            # Fallback when calibration activation is absent: identity whitening.
            x = np.eye(in_dim, dtype=np.float64)
            whitening_source = "identity"
        else:
            x = _to_numpy(x)
            if x.shape[0] != in_dim:
                raise ValueError(
                    f"Activation shape mismatch for {name}: expected first dim {in_dim}, got {x.shape}"
                )
            whitening_source = "activation"

        s = compute_whitening(x, eps=eps)
        ws = w @ s

        u, sigma, vh = np.linalg.svd(ws, full_matrices=False)
        rank = choose_rank(sigma, out_dim=out_dim, in_dim=in_dim, ratio=ratio, min_rank=1)

        u_r = u[:, :rank]
        sigma_r = sigma[:rank]
        vh_r = vh[:rank, :]

        sigma_sqrt = np.sqrt(sigma_r)
        w_u = u_r * sigma_sqrt[np.newaxis, :]

        s_inv = np.linalg.inv(s)
        w_v = (sigma_sqrt[:, np.newaxis] * vh_r) @ s_inv

        w_hat = w_u @ w_v

        low_rank[f"{name}::U"] = w_u.astype(np.float32)
        low_rank[f"{name}::V"] = w_v.astype(np.float32)
        reconstructed[name] = w_hat.astype(np.float32)

        metadata["processed"][name] = {
            "original_shape": [int(out_dim), int(in_dim)],
            "rank": int(rank),
            "ratio": float(ratio),
            "whitening": whitening_source,
            "relative_fro_error": float(np.linalg.norm(w - w_hat) / (np.linalg.norm(w) + 1e-12)),
        }

    return low_rank, reconstructed, metadata


def save_outputs(
    low_rank: Dict[str, np.ndarray],
    reconstructed: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "low_rank_factors.npz", **low_rank)
    np.savez(out_dir / "reconstructed_weights.npz", **reconstructed)
    (out_dir / "decomposition_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVD-LLM low-rank decomposition")
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.25,
        help="Target low-rank parameter ratio in (0, 1]: rank*(out_dim+in_dim)/(out_dim*in_dim)",
    )
    parser.add_argument("--eps", type=float, default=1e-6, help="Diagonal stabilizer for Cholesky")
    parser.add_argument("--weights-env", type=str, default=None, help="Environment variable that stores weight source")
    parser.add_argument(
        "--activations-env",
        type=str,
        default=None,
        help="Environment variable that stores activation source (optional)",
    )
    parser.add_argument(
        "--include-pattern",
        type=str,
        default=r"model\.layers\.",
        help="Only process weights whose names match this regex (default targets transformer block linears)",
    )
    parser.add_argument(
        "--exclude-pattern",
        type=str,
        default=r"(embed|lm_head)",
        help="Skip weights whose names match this regex",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=4096,
        help="Skip matrices whose min(out_dim, in_dim) is larger than this value",
    )
    parser.add_argument("--out-dir", type=str, default="./outputs", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights, weight_source = load_weights_from_env(args.weights_env)
    activations = load_activations_from_env(args.activations_env)

    low_rank, reconstructed, metadata = svd_llm_low_rank(
        weights=weights,
        activations=activations,
        ratio=args.ratio,
        eps=args.eps,
        include_pattern=args.include_pattern,
        exclude_pattern=args.exclude_pattern,
        max_dim=args.max_dim,
    )

    save_outputs(low_rank, reconstructed, metadata, Path(args.out_dir))

    print(f"Loaded weights from: {weight_source}")
    print(f"Processed matrices: {len(metadata.get('processed', {}))}")
    print(f"Skipped matrices: {len(metadata.get('skipped', {}))}")
    print(f"Saved low-rank factors to: {Path(args.out_dir) / 'low_rank_factors.npz'}")
    print(f"Saved reconstructed weights to: {Path(args.out_dir) / 'reconstructed_weights.npz'}")
    print(f"Saved metadata to: {Path(args.out_dir) / 'decomposition_metadata.json'}")


if __name__ == "__main__":
    main()
