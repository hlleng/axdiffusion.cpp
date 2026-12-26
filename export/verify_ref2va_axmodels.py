#!/usr/bin/env python3
"""Inspect compiled Ref2VA `.axmodel` IO schemas and run `pulsar2 run` NPU simulator
verification against official ComfyUI PyTorch FP32 ground truth.

Run inside pulsar2:9.0:
  docker run --rm --entrypoint /bin/bash \
    -v /path/to/workspace:/ws \
    pulsar2:9.0 -c 'python3 /ws/axdiffusion.cpp/export/verify_ref2va_axmodels.py \
      --model /ws/models_staging/ref2va_audio_enc/out_3s/audio_encode_3s.axmodel \
      --input-npy /ws/models_staging/ref2va_audio_enc/verify_gt/in_3s.npy \
      --gt-npy /ws/models_staging/ref2va_audio_enc/verify_gt/gt_3s.npy \
      --work-dir /tmp/verify_audio_3s'
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto

DTYPE_NAMES = {v: k for k, v in TensorProto.DataType.items()}


def inspect_axmodel(model_path: Path):
    m = onnx.load(str(model_path), load_external_data=False)
    ins, outs = [], []
    for vi in m.graph.input:
        tt = vi.type.tensor_type
        shape = [d.dim_value for d in tt.shape.dim]
        ins.append((vi.name, shape, DTYPE_NAMES.get(tt.elem_type, str(tt.elem_type))))
    for vi in m.graph.output:
        tt = vi.type.tensor_type
        shape = [d.dim_value for d in tt.shape.dim]
        outs.append((vi.name, shape, DTYPE_NAMES.get(tt.elem_type, str(tt.elem_type))))
    return ins, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input-npy", type=Path, required=True)
    ap.add_argument("--gt-npy", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--min-cos", type=float, default=0.99)
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()

    ins, outs = inspect_axmodel(args.model)
    print(f"=== AXMODEL: {args.model.name} ({args.model.stat().st_size} bytes / {args.model.stat().st_size / (1<<20):.2f} MiB) ===", flush=True)
    for name, shape, dt in ins:
        print(f"  INPUT:  {name:16s} shape={shape} dtype={dt}", flush=True)
    for name, shape, dt in outs:
        print(f"  OUTPUT: {name:16s} shape={shape} dtype={dt}", flush=True)
    if args.inspect_only:
        return

    assert len(ins) == 1 and len(outs) == 1, f"Expected 1 input & 1 output, got {ins}, {outs}"
    in_name, in_shape, _ = ins[0]
    out_name, out_shape, _ = outs[0]

    x = np.load(args.input_npy).astype(np.float32)
    gt = np.load(args.gt_npy).astype(np.float32)
    assert list(x.shape) == in_shape, f"Input shape mismatch: {x.shape} vs {in_shape}"
    assert list(gt.shape) == out_shape, f"GT shape mismatch: {gt.shape} vs {out_shape}"

    in_dir = args.work_dir / "in" / "0"
    out_dir = args.work_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    x.tofile(in_dir / f"{in_name}.bin")
    list_path = args.work_dir / "list.txt"
    list_path.write_text("0\n")

    cmd = [
        "pulsar2", "run",
        "--model", str(args.model),
        "--input_dir", str(args.work_dir / "in"),
        "--output_dir", str(out_dir),
        "--list", str(list_path),
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, check=True)
    out_bin = out_dir / "0" / f"{out_name}.bin"
    y = np.fromfile(out_bin, dtype=np.float32).reshape(out_shape)

    yf, gf = y.flatten().astype(np.float64), gt.flatten().astype(np.float64)
    cos = float(np.dot(yf, gf) / (np.linalg.norm(yf) * np.linalg.norm(gf) + 1e-12))
    diff = np.abs(yf - gf)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    rel_l2 = float(np.linalg.norm(yf - gf) / (np.linalg.norm(gf) + 1e-12))
    print(
        f"[VERIFY {args.model.name} vs ComfyUI PyTorch FP32]\n"
        f"  cos={cos:.7f}  rel_l2={rel_l2:.5f}  max_abs_err={max_err:.4e}  mean_abs_err={mean_err:.4e}\n"
        f"  axmodel: min={y.min():.4f} max={y.max():.4f} mean={y.mean():.4f} std={y.std():.4f}\n"
        f"  pytorch: min={gt.min():.4f} max={gt.max():.4f} mean={gt.mean():.4f} std={gt.std():.4f}",
        flush=True,
    )
    assert cos >= args.min_cos, f"Cosine similarity {cos:.6f} < {args.min_cos}!"


if __name__ == "__main__":
    main()
