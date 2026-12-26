#!/usr/bin/env python3
"""Convert any ComfyUI MiniMax-H3 pruned checkpoint (fp8_scaled, int8_convrot, or bf16 —
such as FL2VA, Ref2VA, Hybrid b25-49, or Cobijada Uncensored) into AX8860 `dit_fp8/` format:
  - `shared.pt` (safetensors container, 4096-aligned large tensors)
  - `blocks/block0..49.pt` (safetensors containers with U8 FP8 E4M3 codes, BF16 scales, BF16 LoRA & AdaLN)
  - `meta.json`

Scale layouts match compiled AX8860 `dit_stream` kernels:
  - qkv.scales: [21504, 42]  BF16 (per-row x 128-group or broadcast per-tensor)
  - out.scales: [5376, 56]   BF16 (per-row x 128-group or broadcast per-tensor)
  - fc1.scales: [224, 42]    BF16 (128x128 block scales)
  - fc2.scales: [42, 112]    BF16 (128x128 block scales)

Supports optional `--lora` to bake a default LoRA (or zero LoRA slots when omitted) and
`--hybrid-adaln` + `--hybrid-start N` to splice Ref2VA AdaLN onto blocks N..49.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


_HADAMARD_CACHE: dict[int, torch.Tensor] = {}


def build_regular_hadamard(size: int = 256) -> torch.Tensor:
    """Normalized regular symmetric Hadamard matrix matching comfy_kitchen ConvRot."""
    h = _HADAMARD_CACHE.get(size)
    if h is None:
        h4 = torch.tensor(
            [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            dtype=torch.float32,
        )
        h = h4
        cur = 4
        while cur < size:
            h = torch.kron(h, h4)
            cur *= 4
        h = (h / math.sqrt(size)).contiguous()
        _HADAMARD_CACHE[size] = h
    return h


PROJ_SPECS = {
    "qkv": ("attn.qkv_proj", 21504, 5376, 384, "rows"),
    "out": ("attn.out_proj", 5376, 7168, 128, "rows"),
    "fc1": ("mlp.fc1", 28672, 5376, 128, "compressed"),
    "fc2": ("mlp.fc2", 5376, 14336, 128, "compressed"),
}

SHARED_MAP = [
    ("adaln_t_table", "adaln_t_table", torch.float32),
    ("rope.inv_freq", "rope.inv_freq", torch.float32),
    ("condition_proj.weight", "condition_proj.weight", torch.bfloat16),
    ("condition_proj.bias", "condition_proj.bias", torch.bfloat16),
    ("video_patch_proj.weight", "video_patch_proj.weight", torch.bfloat16),
    ("video_patch_proj.bias", "video_patch_proj.bias", torch.bfloat16),
    ("audio_patch_proj.weight", "audio_patch_proj.weight", torch.bfloat16),
    ("audio_patch_proj.bias", "audio_patch_proj.bias", torch.bfloat16),
    ("final_layer.norm.weight", "final.norm", torch.bfloat16),
    ("final_layer.adaln_proj.linear.weight", "final.adaln_w", torch.bfloat16),
    ("final_layer.adaln_proj.linear.bias", "final.adaln_b", torch.bfloat16),
    ("final_layer.video_out.weight", "final.video_out.w", torch.bfloat16),
    ("final_layer.video_out.bias", "final.video_out.b", torch.bfloat16),
    ("final_layer.audio_out.weight", "final.audio_out.w", torch.bfloat16),
    ("final_layer.audio_out.bias", "final.audio_out.b", torch.bfloat16),
    ("token_refiner.final_norm.weight", "tr.final_norm", torch.bfloat16),
]
for _i in range(2):
    for _src, _dst in [
        ("norm1.weight", "norm1.weight"),
        ("norm2.weight", "norm2.weight"),
        ("attn.q_norm.weight", "attn.q_norm.weight"),
        ("attn.k_norm.weight", "attn.k_norm.weight"),
        ("attn.qkv_proj.weight", "attn.qkv_proj"),
        ("attn.out_proj.weight", "attn.out_proj"),
        ("mlp.fc1.weight", "mlp.fc1"),
        ("mlp.fc2.weight", "mlp.fc2"),
    ]:
        SHARED_MAP.append((f"token_refiner.blocks.{_i}.{_src}", f"tr.{_i}.{_dst}", torch.bfloat16))


def save_aligned_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write a safetensors file with >=4096-byte tensors 4096-aligned (matches AX8860 LayerStreamer direct IO)."""
    items = []
    for k, t in tensors.items():
        t = t.contiguous().cpu()
        if t.dtype == torch.bfloat16:
            dt = "BF16"
            raw = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.float32:
            dt = "F32"
            raw = t.numpy().tobytes()
        elif t.dtype == torch.uint8:
            dt = "U8"
            raw = t.numpy().tobytes()
        elif t.dtype == torch.float8_e4m3fn:
            dt = "U8"
            raw = t.view(torch.uint8).numpy().tobytes()
        else:
            raise ValueError(f"Unsupported output dtype {t.dtype} for {k}")
        items.append((k, dt, list(t.shape), raw))

    # Large multiples of 4096 first so data_offsets stay page-aligned
    items.sort(key=lambda x: (0 if len(x[3]) % 4096 == 0 else 1, x[0]))
    hdr = {}
    off = 0
    for k, dt, shape, raw in items:
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    js = json.dumps({"__metadata__": {"format": "pt"}, **hdr}, separators=(",", ":")).encode("utf-8")
    pad = (-(8 + len(js))) % 4096
    js += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, _, raw in items:
            f.write(raw)


def find_key(f, suffix: str) -> str:
    for pfx in ("", "model.diffusion_model.", "diffusion_model."):
        k = pfx + suffix
        if k in f.keys():
            return k
    raise KeyError(suffix)


def dequantize_weight(f, base_key: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return (tensor, optional_fp8_scale_if_already_fp8_scaled)."""
    wk = find_key(f, base_key + ".weight")
    w = f.get_tensor(wk)
    sk = None
    for pfx in ("", "model.diffusion_model.", "diffusion_model."):
        if pfx + base_key + ".weight_scale" in f.keys():
            sk = pfx + base_key + ".weight_scale"
            break
    qk = None
    for pfx in ("", "model.diffusion_model.", "diffusion_model."):
        if pfx + base_key + ".comfy_quant" in f.keys():
            qk = pfx + base_key + ".comfy_quant"
            break

    # Case 1: already ComfyUI fp8_scaled (F8_E4M3 + scalar weight_scale)
    if w.dtype == torch.float8_e4m3fn and sk is not None:
        sc = f.get_tensor(sk).float()
        if sc.numel() == 1:
            return w, sc
        # Non-scalar FP8 scale (per-row or blockwise): dequantize to FP32 and re-quantize cleanly
        if sc.ndim == 1:
            sc = sc.reshape(-1, 1)
        elif sc.ndim == 2 and sc.shape != w.shape:
            sc = sc.repeat_interleave(w.shape[0] // sc.shape[0], dim=0).repeat_interleave(w.shape[1] // sc.shape[1], dim=1)
        return w.float() * sc, None

    # Case 2: INT8 (rowwise or int8_convrot)
    if w.dtype == torch.int8:
        scale = f.get_tensor(sk).float() if sk else torch.ones((w.shape[0], 1), dtype=torch.float32)
        if scale.ndim == 1:
            scale = scale.reshape(-1, 1)
        w_f32 = w.float() * scale
        qmeta = {}
        if qk is not None:
            qmeta = json.loads(bytes(f.get_tensor(qk).tolist()).decode("utf-8"))
        fmt = qmeta.get("format", "int8_rowwise")
        use_convrot = bool(qmeta.get("convrot", False)) or ("convrot" in fmt)
        if use_convrot:
            gs = int(qmeta.get("convrot_groupsize", 256))
            oc, ic = w_f32.shape
            h = build_regular_hadamard(gs)
            # Exact inverse of W_rot = W @ H^T (H is orthogonal & symmetric, matches comfy_kitchen bit-for-bit)
            w_f32 = torch.matmul(w_f32.reshape(oc, ic // gs, gs), h).reshape(oc, ic)
        return w_f32, None

    # Case 3: BF16 / FP16 / FP32
    return w.float(), None


def quantize_to_dit_fp8(w: torch.Tensor, existing_scale: torch.Tensor | None, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [OC, IC] matrix to (codes[OC,IC] U8 E4M3, scales BF16) matching AX8860 dit_stream."""
    oc, ic = w.shape
    assert oc % 128 == 0 and ic % 128 == 0
    if existing_scale is not None and w.dtype == torch.float8_e4m3fn:
        s_val = existing_scale.reshape(1).to(torch.bfloat16)
        if layout == "rows":
            scales = s_val.expand(oc, ic // 128).contiguous()
        else:
            scales = s_val.expand(oc // 128, ic // 128).contiguous()
        return w.view(torch.uint8).contiguous(), scales

    # High-precision 128x128 blockwise FP8 E4M3 quantization (uniform within each 128x128 tile)
    blocks = w.reshape(oc // 128, 128, ic // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    sc_blk = (amax / 448.0).to(torch.bfloat16)
    sc_f32 = sc_blk.float()
    q = (blocks / sc_f32[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    codes = q.reshape(oc, ic).view(torch.uint8).contiguous()
    if layout == "rows":
        scales = sc_blk.repeat_interleave(128, dim=0).contiguous()
    else:
        scales = sc_blk.contiguous()
    return codes, scales


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ComfyUI MiniMax-H3 pruned checkpoint (.safetensors)")
    ap.add_argument("--out", required=True, help="Output dit_fp8/ directory")
    ap.add_argument("--hybrid-adaln", default="", help="Optional Ref2VA AdaLN safetensors overlay")
    ap.add_argument("--hybrid-start", type=int, default=25, help="First block index taking Ref2VA AdaLN (default 25)")
    ap.add_argument("--lora-source-dir", default="", help="Optional existing dit_fp8/blocks/ to copy baked LoRA slots from")
    ap.add_argument("--blocks-range", default="0:50", help="Optional start:end block slice for partial rebuilds")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    b0, b1 = map(int, args.blocks_range.split(":"))

    adaln_ov = safe_open(args.hybrid_adaln, framework="pt", device="cpu") if args.hybrid_adaln else None
    t0 = time.time()

    with safe_open(args.ckpt, framework="pt", device="cpu") as f:
        if b0 == 0:
            shared = {}
            for src_suf, dst_name, dt in SHARED_MAP:
                k = find_key(f, src_suf)
                shared[dst_name] = f.get_tensor(k).to(dt)
            save_aligned_safetensors(out / "shared.pt", shared)
            print(f"[convert] wrote shared.pt ({len(shared)} tensors) in {time.time()-t0:.1f}s", flush=True)

        for b in range(b0, b1):
            tb = time.time()
            blk = {}
            for k_suf, dst in [
                (f"blocks.{b}.norm1.weight", "norm1"),
                (f"blocks.{b}.norm2.weight", "norm2"),
                (f"blocks.{b}.attn.q_norm.weight", "q_norm"),
                (f"blocks.{b}.attn.k_norm.weight", "k_norm"),
            ]:
                blk[dst] = f.get_tensor(find_key(f, k_suf)).to(torch.bfloat16)

            aw_key = f"blocks.{b}.adaln_proj.linear.weight"
            ab_key = f"blocks.{b}.adaln_proj.linear.bias"
            if adaln_ov is not None and b >= args.hybrid_start and aw_key in adaln_ov.keys():
                blk["adaln_w"] = adaln_ov.get_tensor(aw_key).to(torch.bfloat16)
                blk["adaln_b"] = adaln_ov.get_tensor(ab_key).to(torch.bfloat16)
            else:
                blk["adaln_w"] = f.get_tensor(find_key(f, aw_key)).to(torch.bfloat16)
                blk["adaln_b"] = f.get_tensor(find_key(f, ab_key)).to(torch.bfloat16)

            src_lora = None
            if args.lora_source_dir:
                cand = Path(args.lora_source_dir) / f"block{b}.pt"
                if cand.is_file():
                    src_lora = safe_open(str(cand), framework="pt", device="cpu")

            for pfx, (mod_suf, oc, ic, rank, layout) in PROJ_SPECS.items():
                w, sc = dequantize_weight(f, f"blocks.{b}.{mod_suf}")
                codes, scales = quantize_to_dit_fp8(w, sc, layout)
                blk[f"{pfx}.codes"] = codes
                blk[f"{pfx}.scales"] = scales
                if src_lora is not None:
                    blk[f"{pfx}.lora_A"] = src_lora.get_tensor(f"{pfx}.lora_A")
                    blk[f"{pfx}.lora_B"] = src_lora.get_tensor(f"{pfx}.lora_B")
                else:
                    blk[f"{pfx}.lora_A"] = torch.zeros((rank, ic), dtype=torch.bfloat16)
                    blk[f"{pfx}.lora_B"] = torch.zeros((oc, rank), dtype=torch.bfloat16)

            save_aligned_safetensors(out / "blocks" / f"block{b}.pt", blk)
            if b == b0 or (b + 1) % 5 == 0 or b == b1 - 1:
                print(f"[convert] block {b+1}/{b1} done ({time.time()-tb:.2f}s)", flush=True)

    meta = {
        "ckpt": str(args.ckpt),
        "hybrid_adaln": str(args.hybrid_adaln),
        "hybrid_start": args.hybrid_start if args.hybrid_adaln else None,
        "format": "block_fp8 base-code + bf16 runtime lora bypass",
        "bypass": True,
        "scale_layout": {"qkv": "rows", "out": "rows", "fc1": "compressed", "fc2": "compressed"},
        "n_blocks": 50,
        "ranks": {"qkv": 384, "out": 128, "fc1": 128, "fc2": 128},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[convert] ALL DONE in {time.time()-t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
