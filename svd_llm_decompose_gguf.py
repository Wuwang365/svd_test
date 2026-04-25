#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import gguf
import numpy as np
from gguf.quants import dequantize, quantize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SVD-LLM low-rank decomposition for GGUF weights.")
    p.add_argument(
        "--ratio",
        type=float,
        default=0.25,
        help="Target low-rank parameter ratio in (0, 1]: rank*(out_dim+in_dim)/(out_dim*in_dim)",
    )
    p.add_argument("--eps", type=float, default=1e-6, help="Diagonal stabilizer for Cholesky")
    p.add_argument("--weights-env", type=str, default="LLM_WEIGHTS", help="Environment variable storing GGUF model path")
    p.add_argument(
        "--activations-env",
        type=str,
        default="LLM_ACTIVATIONS",
        help="Environment variable storing activation npz path",
    )
    p.add_argument(
        "--include-pattern",
        type=str,
        default=r"^blk\.\d+\.(attn|ffn)_(q|k|v|output|gate|up|down)\.weight$",
        help="Only process tensor names matching this regex",
    )
    p.add_argument("--exclude-pattern", type=str, default=None, help="Skip tensor names matching this regex")
    p.add_argument("--max-dim", type=int, default=4096, help="Skip matrices whose min(out_dim, in_dim) > max_dim")
    p.add_argument(
        "--reconstruct-qtype",
        type=str,
        default="same",
        choices=["same", "f16", "f32"],
        help="Type for reconstructed tensors: same(quantize back to original), f16, f32",
    )
    p.add_argument("--out-dir", type=str, default="./outputs_gguf", help="Output directory")
    p.add_argument(
        "--reconstructed-npz",
        type=str,
        default=None,
        help="Optional reconstructed_weights.npz path; when set, skip SVD and only write GGUF",
    )
    return p.parse_args()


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


def compute_whitening(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xx_t = x @ x.T
    xx_t = xx_t + eps * np.eye(xx_t.shape[0], dtype=xx_t.dtype)
    return np.linalg.cholesky(xx_t)


def format_bytes(num_bytes: int | float) -> str:
    value = float(num_bytes)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def add_human_storage_fields(storage: Dict[str, Any]) -> None:
    for key, value in list(storage.items()):
        if "_bytes" in key and not key.endswith("_human") and isinstance(value, (int, float)):
            storage[f"{key}_human"] = format_bytes(value)


def pad_last_dim(arr: np.ndarray, multiple: int) -> Tuple[np.ndarray, int]:
    pad = (-arr.shape[-1]) % multiple
    if pad == 0:
        return np.ascontiguousarray(arr), 0
    pad_width = [(0, 0)] * arr.ndim
    pad_width[-1] = (0, pad)
    return np.ascontiguousarray(np.pad(arr, pad_width, mode="constant")), pad


def quantize_low_rank_factors_q4_0(
    low_rank: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    qtype = gguf.GGMLQuantizationType.Q4_0
    quantized: Dict[str, np.ndarray] = {}
    storage = metadata.setdefault("storage", {})
    storage["low_rank_factor_bytes_q4_0"] = 0

    for factor_name, factor in low_rank.items():
        if "::" not in factor_name:
            continue
        tensor_name, factor_kind = factor_name.rsplit("::", 1)
        factor_f32 = np.asarray(factor, dtype=np.float32)
        padded, pad = pad_last_dim(factor_f32, multiple=32)
        q_factor = quantize(padded, qtype)
        quantized[factor_name] = q_factor

        q_bytes = int(q_factor.nbytes)
        storage["low_rank_factor_bytes_q4_0"] += q_bytes

        tensor_meta = metadata.get("processed", {}).get(tensor_name)
        if tensor_meta is None:
            continue
        q4_meta = tensor_meta.setdefault("storage", {}).setdefault(
            "q4_0_factors",
            {
                "quantization_type": qtype.name,
                "factor_bytes": 0,
                "factors": {},
            },
        )
        q4_meta["factor_bytes"] += q_bytes
        q4_meta["factors"][factor_kind] = {
            "original_shape": [int(x) for x in factor_f32.shape],
            "padded_shape": [int(x) for x in padded.shape],
            "padding_last_dim": int(pad),
            "quantized_shape": [int(x) for x in q_factor.shape],
            "quantized_dtype": str(q_factor.dtype),
            "quantized_bytes": q_bytes,
        }

    for tensor_meta in metadata.get("processed", {}).values():
        q4_meta = tensor_meta.get("storage", {}).get("q4_0_factors")
        if q4_meta:
            add_human_storage_fields(q4_meta)
            for factor_meta in q4_meta["factors"].values():
                add_human_storage_fields(factor_meta)

    add_human_storage_fields(storage)
    return quantized


def find_weight_path_from_env(explicit_env: str) -> Path:
    candidates: Iterable[str] = [explicit_env] if explicit_env else []
    if not explicit_env:
        candidates = [
            "LLM_WEIGHTS",
            "MODEL_WEIGHTS",
            "WEIGHTS_PATH",
            "MODEL_PATH",
            "CHECKPOINT_PATH",
        ]
    for key in candidates:
        value = os.environ.get(key)
        if not value:
            continue
        p = Path(value)
        if p.exists() and p.is_file() and p.suffix.lower() == ".gguf":
            return p
    raise RuntimeError("Cannot find GGUF weight file from environment variables.")


def load_activations_from_env(explicit_env: str) -> Dict[str, np.ndarray]:
    keys = [explicit_env] if explicit_env else ["LLM_ACTIVATIONS", "ACTIVATIONS_PATH", "CALIB_ACTIVATIONS"]
    for key in keys:
        if not key:
            continue
        value = os.environ.get(key)
        if not value:
            continue
        p = Path(value)
        if p.exists() and p.is_file() and p.suffix.lower() == ".npz":
            with np.load(p, allow_pickle=False) as data:
                return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    return {}


def load_gguf_tensors(path: Path) -> Tuple[gguf.GGUFReader, Dict[str, gguf.ReaderTensor]]:
    reader = gguf.GGUFReader(path)
    tensor_map = {t.name: t for t in reader.tensors}
    return reader, tensor_map


def dequant_tensor_to_f32(t: gguf.ReaderTensor) -> np.ndarray:
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        arr = np.asarray(t.data, dtype=np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.F16:
        arr = np.asarray(t.data, dtype=np.float16).astype(np.float32)
    else:
        arr = dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr)


def decompose_tensors(
    tensors: Dict[str, gguf.ReaderTensor],
    activations: Dict[str, np.ndarray],
    ratio: float,
    eps: float,
    include_pattern: str | None,
    exclude_pattern: str | None,
    max_dim: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, np.ndarray]]:
    include_re = re.compile(include_pattern) if include_pattern else None
    exclude_re = re.compile(exclude_pattern) if exclude_pattern else None

    reconstructed: Dict[str, np.ndarray] = {}
    low_rank: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Any] = {
        "processed": {},
        "skipped": {},
        "storage": {
            "original_raw_bytes": 0,
            "dense_f32_bytes": 0,
            "low_rank_factor_bytes_f32": 0,
            "original_params": 0,
            "low_rank_factor_params": 0,
        },
    }

    for name, t in tensors.items():
        if len(t.shape) != 2:
            metadata["skipped"][name] = {"shape": [int(x) for x in t.shape], "reason": "not_2d"}
            continue
        if include_re and include_re.search(name) is None:
            metadata["skipped"][name] = {"shape": [int(x) for x in t.shape], "reason": "name_not_included"}
            continue
        if exclude_re and exclude_re.search(name):
            metadata["skipped"][name] = {"shape": [int(x) for x in t.shape], "reason": "name_excluded"}
            continue

        w = dequant_tensor_to_f32(t).astype(np.float64, copy=False)
        out_dim, in_dim = w.shape
        min_dim = min(out_dim, in_dim)

        if min_dim > max_dim:
            metadata["skipped"][name] = {
                "shape": [int(out_dim), int(in_dim)],
                "reason": f"min_dim_exceeds_max_dim({max_dim})",
            }
            continue

        x = activations.get(name)
        if x is None:
            x = np.eye(in_dim, dtype=np.float64)
            whitening_source = "identity"
        else:
            x = np.asarray(x, dtype=np.float64)
            if x.ndim == 1:
                x = x.reshape(1, -1)
            if x.ndim != 2:
                raise ValueError(f"Activation for {name} must be 2D, got {x.shape}")
            if x.shape[0] != in_dim:
                raise ValueError(
                    f"Activation shape mismatch for {name}: expected first dim {in_dim}, got {x.shape[0]}"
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

        w_u_f32 = w_u.astype(np.float32)
        w_v_f32 = w_v.astype(np.float32)
        low_rank[f"{name}::U"] = w_u_f32
        low_rank[f"{name}::V"] = w_v_f32
        reconstructed[name] = w_hat.astype(np.float32)

        original_params = int(out_dim * in_dim)
        low_rank_params = int(w_u_f32.size + w_v_f32.size)
        original_raw_bytes = int(np.asarray(t.data).nbytes)
        dense_f32_bytes = int(original_params * np.dtype(np.float32).itemsize)
        low_rank_factor_bytes = int(w_u_f32.nbytes + w_v_f32.nbytes)

        storage = metadata["storage"]
        storage["original_raw_bytes"] += original_raw_bytes
        storage["dense_f32_bytes"] += dense_f32_bytes
        storage["low_rank_factor_bytes_f32"] += low_rank_factor_bytes
        storage["original_params"] += original_params
        storage["low_rank_factor_params"] += low_rank_params

        tensor_storage = {
            "original_params": original_params,
            "low_rank_factor_params": low_rank_params,
            "original_raw_bytes": original_raw_bytes,
            "dense_f32_bytes": dense_f32_bytes,
            "low_rank_factor_bytes_f32": low_rank_factor_bytes,
            "low_rank_factor_shapes": {
                "U": [int(x) for x in w_u_f32.shape],
                "V": [int(x) for x in w_v_f32.shape],
            },
            "low_rank_vs_dense_f32_ratio": float(low_rank_factor_bytes / dense_f32_bytes),
            "low_rank_vs_original_raw_ratio": (
                float(low_rank_factor_bytes / original_raw_bytes) if original_raw_bytes else None
            ),
        }
        add_human_storage_fields(tensor_storage)

        metadata["processed"][name] = {
            "original_shape": [int(out_dim), int(in_dim)],
            "rank": int(rank),
            "ratio": float(ratio),
            "whitening": whitening_source,
            "relative_fro_error": float(np.linalg.norm(w - w_hat) / (np.linalg.norm(w) + 1e-12)),
            "tensor_type": t.tensor_type.name,
            "storage": tensor_storage,
        }

    storage = metadata["storage"]
    storage["low_rank_vs_dense_f32_ratio"] = (
        float(storage["low_rank_factor_bytes_f32"] / storage["dense_f32_bytes"])
        if storage["dense_f32_bytes"]
        else None
    )
    storage["low_rank_vs_original_raw_ratio"] = (
        float(storage["low_rank_factor_bytes_f32"] / storage["original_raw_bytes"])
        if storage["original_raw_bytes"]
        else None
    )
    add_human_storage_fields(storage)

    return reconstructed, metadata, low_rank


def copy_kv_fields(writer: gguf.GGUFWriter, reader: gguf.GGUFReader, file_type_override: int | None) -> None:
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        if key == "general.architecture":
            continue
        value = field.contents()
        if key == "general.file_type" and file_type_override is not None:
            value = int(file_type_override)
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(key, value, gguf.GGUFValueType.ARRAY, field.types[1])
        else:
            writer.add_key_value(key, value, field.types[0])


def write_reconstructed_gguf(
    reader: gguf.GGUFReader,
    reconstructed: Dict[str, np.ndarray],
    out_path: Path,
    reconstruct_qtype: str,
) -> Dict[str, int]:
    arch = reader.fields["general.architecture"].contents()
    file_type_override = None
    if reconstruct_qtype == "f16":
        file_type_override = int(gguf.LlamaFileType.MOSTLY_F16.value)
    elif reconstruct_qtype == "f32":
        file_type_override = int(gguf.LlamaFileType.ALL_F32.value)

    writer = gguf.GGUFWriter(path=str(out_path), arch=arch)
    copy_kv_fields(writer, reader, file_type_override=file_type_override)

    replaced = 0
    kept = 0
    for t in reader.tensors:
        arr = reconstructed.get(t.name)
        if arr is None:
            # Re-emit unchanged tensors safely in their original type.
            base_arr = dequant_tensor_to_f32(t)
            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                writer.add_tensor(t.name, base_arr.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            elif t.tensor_type == gguf.GGMLQuantizationType.F16:
                writer.add_tensor(t.name, base_arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            else:
                q_arr = quantize(base_arr.astype(np.float32), t.tensor_type)
                writer.add_tensor(t.name, q_arr, raw_dtype=t.tensor_type)
            kept += 1
            continue

        arr = np.ascontiguousarray(arr)
        if reconstruct_qtype == "same":
            if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
                if t.tensor_type == gguf.GGMLQuantizationType.F16:
                    writer.add_tensor(t.name, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
                else:
                    writer.add_tensor(t.name, arr.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            else:
                q_arr = quantize(arr.astype(np.float32), t.tensor_type)
                writer.add_tensor(t.name, q_arr, raw_dtype=t.tensor_type)
        elif reconstruct_qtype == "f16":
            writer.add_tensor(t.name, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            writer.add_tensor(t.name, arr.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        replaced += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    return {"replaced": replaced, "kept": kept}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gguf_path = find_weight_path_from_env(args.weights_env)
    reader, tensor_map = load_gguf_tensors(gguf_path)
    activations: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Any] = {"processed": {}, "skipped": {}}

    if args.reconstructed_npz:
        reconstructed_path = Path(args.reconstructed_npz)
        if not reconstructed_path.exists():
            raise FileNotFoundError(f"reconstructed-npz not found: {reconstructed_path}")
        with np.load(reconstructed_path, allow_pickle=False) as data:
            reconstructed = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    else:
        activations = load_activations_from_env(args.activations_env)
        reconstructed, metadata, low_rank = decompose_tensors(
            tensors=tensor_map,
            activations=activations,
            ratio=args.ratio,
            eps=args.eps,
            include_pattern=args.include_pattern,
            exclude_pattern=args.exclude_pattern,
            max_dim=args.max_dim,
        )
        low_rank_path = out_dir / "low_rank_factors.npz"
        low_rank_q4_path = out_dir / "low_rank_factors_q4_0.npz"
        reconstructed_path = out_dir / "reconstructed_weights.npz"
        np.savez(low_rank_path, **low_rank)
        low_rank_q4 = quantize_low_rank_factors_q4_0(low_rank, metadata)
        np.savez(low_rank_q4_path, **low_rank_q4)
        np.savez(reconstructed_path, **reconstructed)
        metadata.setdefault("storage", {})["low_rank_factors_npz_bytes"] = int(low_rank_path.stat().st_size)
        metadata.setdefault("storage", {})["low_rank_factors_q4_0_npz_bytes"] = int(low_rank_q4_path.stat().st_size)
        metadata.setdefault("storage", {})["reconstructed_weights_npz_bytes"] = int(reconstructed_path.stat().st_size)
        if metadata["storage"].get("dense_f32_bytes"):
            metadata["storage"]["low_rank_q4_0_vs_dense_f32_ratio"] = float(
                metadata["storage"]["low_rank_factor_bytes_q4_0"] / metadata["storage"]["dense_f32_bytes"]
            )
        if metadata["storage"].get("original_raw_bytes"):
            metadata["storage"]["low_rank_q4_0_vs_original_raw_ratio"] = float(
                metadata["storage"]["low_rank_factor_bytes_q4_0"] / metadata["storage"]["original_raw_bytes"]
            )
        add_human_storage_fields(metadata["storage"])

    out_gguf = out_dir / f"{gguf_path.stem}.svd_reconstructed.gguf"
    io_stats = write_reconstructed_gguf(reader, reconstructed, out_gguf, reconstruct_qtype=args.reconstruct_qtype)

    report = {
        "source_gguf": str(gguf_path),
        "activations_count": len(activations),
        "processed_count": len(metadata.get("processed", {})),
        "skipped_count": len(metadata.get("skipped", {})),
        "replaced_tensor_count": io_stats["replaced"],
        "kept_tensor_count": io_stats["kept"],
        "output_gguf": str(out_gguf),
        "ratio": args.ratio,
        "eps": args.eps,
        "reconstruct_qtype": args.reconstruct_qtype,
        "low_rank_factors_npz": str(out_dir / "low_rank_factors.npz") if not args.reconstructed_npz else None,
        "low_rank_factors_q4_0_npz": str(out_dir / "low_rank_factors_q4_0.npz") if not args.reconstructed_npz else None,
        "reconstructed_weights_npz": str(out_dir / "reconstructed_weights.npz") if not args.reconstructed_npz else None,
        "metadata": metadata if metadata else {},
    }
    (out_dir / "decomposition_metadata.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Loaded GGUF: {gguf_path}")
    print(f"Loaded activations: {len(activations)}")
    print(f"Processed tensors: {len(metadata.get('processed', {}))}")
    print(f"Skipped tensors: {len(metadata.get('skipped', {}))}")
    if not args.reconstructed_npz:
        print(f"Saved low-rank factors: {out_dir / 'low_rank_factors.npz'}")
        print(f"Saved Q4_0 low-rank factors: {out_dir / 'low_rank_factors_q4_0.npz'}")
        print(f"Saved reconstructed weights: {out_dir / 'reconstructed_weights.npz'}")
        storage = metadata.get("storage", {})
        print(f"Low-rank factor size(fp32 raw): {storage.get('low_rank_factor_bytes_f32_human', '0 B')}")
        print(f"Low-rank factors npz size: {storage.get('low_rank_factors_npz_bytes_human', '0 B')}")
        print(f"Low-rank factor size(Q4_0 packed): {storage.get('low_rank_factor_bytes_q4_0_human', '0 B')}")
        print(f"Low-rank factors Q4_0 npz size: {storage.get('low_rank_factors_q4_0_npz_bytes_human', '0 B')}")
        print(f"Low-rank/dense-fp32 ratio: {storage.get('low_rank_vs_dense_f32_ratio')}")
        print(f"Low-rank/original-raw ratio: {storage.get('low_rank_vs_original_raw_ratio')}")
        print(f"Low-rank-Q4_0/dense-fp32 ratio: {storage.get('low_rank_q4_0_vs_dense_f32_ratio')}")
        print(f"Low-rank-Q4_0/original-raw ratio: {storage.get('low_rank_q4_0_vs_original_raw_ratio')}")
    print(f"Saved reconstructed GGUF: {out_gguf}")
    print(f"Saved metadata: {out_dir / 'decomposition_metadata.json'}")


if __name__ == "__main__":
    main()
