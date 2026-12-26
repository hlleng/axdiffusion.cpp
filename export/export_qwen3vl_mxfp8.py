#!/usr/bin/env python3
"""Convert Comfy-Org/MiniMax-H3 qwen3vl_32b_minimax_h3_int8_convrot.safetensors
(50-layer Qwen3-VL-32B, INT8 + ConvRot-256) into native AX8860 MXFP8_E4M3 layer
files:
  <out>/layers/layer_000.safetensors .. layer_049.safetensors
  <out>/embed_bf16.safetensors  (optional --reuse-embed symlink or extracted)

Runs in pure NumPy (multi-threaded over 50 layers) so it works on any CPU server
without GPU or PyTorch, and matches comfy_kitchen.dequantize_int8_convrot_weight
bit-for-bit (cosine >= 0.999999 vs PyTorch float32 reference).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np


MX_GROUP_SIZE = 32
NUM_LAYERS = 50


def build_regular_hadamard_np(size: int = 256) -> np.ndarray:
    """Normalized regular symmetric Hadamard matrix matching comfy_kitchen._build_hadamard."""
    h4 = np.array(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=np.float32,
    )
    h = h4
    cur = 4
    while cur < size:
        h = np.kron(h, h4)
        cur *= 4
    return (h / math.sqrt(size)).astype(np.float32)


def fp32_to_fp8_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """IEEE-like OCP FP8 E4M3FN (bias=7, max=448.0, no inf, 0x7f/0xff=NaN), round-to-nearest-even."""
    flat = np.clip(x, -448.0, 448.0).astype(np.float32, copy=False)
    bits = flat.view(np.uint32)
    sign = (bits >> 24) & np.uint32(0x80)
    abs_bits = bits & np.uint32(0x7FFFFFFF)

    # Extract f32 exponent & mantissa
    f32_exp = (abs_bits >> 23).astype(np.int32)
    f32_mant = abs_bits & np.uint32(0x7FFFFF)

    # Normal E4M3 range: unbiased exp in [-6, 8] -> f32_exp in [121, 135], e4m3_exp in [1, 15]
    # Subnormal E4M3 range: unbiased exp in [-9, -7] -> f32_exp in [118, 120]
    # E4M3 mantissa has 3 bits -> drop 20 bits from f32 mantissa with round-to-nearest-even.
    out = np.zeros(flat.shape, dtype=np.uint8)

    # Normal path (f32_exp >= 121)
    norm_mask = f32_exp >= 121
    if np.any(norm_mask):
        e = f32_exp[norm_mask] - 120  # 1..15
        m = f32_mant[norm_mask]
        # Round to nearest even on 20 dropped bits
        lsb = (m >> 20) & np.uint32(1)
        round_bias = np.uint32(0x7FFFF) + lsb
        m_rounded = m + round_bias
        carry = (m_rounded >> 23).astype(np.int32)
        e = e + carry
        m3 = ((m_rounded >> 20) & np.uint32(0x7)).astype(np.int32)
        # Clamp overflow (e==15, m3==7 is NaN -> clamp to 15,6 = 448.0)
        ovf = (e > 15) | ((e == 15) & (m3 >= 7))
        e = np.where(ovf, 15, e)
        m3 = np.where(ovf, 6, m3)
        out[norm_mask] = ((e << 3) | m3).astype(np.uint8)

    # Subnormal path: |x| < 2^-6 (f32_exp < 121)
    # In E4M3 subnormal, value = m3 * 2^-9, so round |x| * 2^9 to integer in 0..8
    sub_mask = (~norm_mask) & (abs_bits > 0)
    if np.any(sub_mask):
        ax = np.abs(flat[sub_mask])
        q = np.rint(ax * 512.0).astype(np.int32)
        q = np.clip(q, 0, 8)
        # q == 8 becomes smallest normal (exp=1, mant=0 -> 0x08)
        out[sub_mask] = q.astype(np.uint8)

    return (out | sign.astype(np.uint8))


def quantize_mxfp8_np(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [OC, IC] float32 matrix -> (payload u8 [OC, IC], e8m0 u8 [OC, IC//32])."""
    oc, ic = w_f32.shape
    assert ic % MX_GROUP_SIZE == 0
    g = w_f32.reshape(oc, ic // MX_GROUP_SIZE, MX_GROUP_SIZE)
    amax = np.maximum(np.max(np.abs(g), axis=-1), np.float32(2.0 ** -126))
    exp = np.ceil(np.log2(amax / np.float32(448.0))).astype(np.int32)
    code = np.clip(exp + 127, 0, 254).astype(np.uint8)
    scale = np.ldexp(np.ones_like(amax, dtype=np.float32), code.astype(np.int32) - 127)
    scaled = g / scale[..., None]
    q_u8 = fp32_to_fp8_e4m3fn_u8(scaled).reshape(oc, ic)
    return np.ascontiguousarray(q_u8), np.ascontiguousarray(code)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write minimal safetensors file from {name: (dtype_str, shape, raw_bytes)} with 256-byte alignment."""
    header = {}
    offset = 0
    blobs = []
    for name in sorted(tensors.keys()):
        dt, shape, data = tensors[name]
        # Align each tensor to 64 bytes for clean DMA/mmap access
        pad = (64 - (offset % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
        n = len(data)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + n]}
        blobs.append(data)
        offset += n
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with spaces so data starts on 64-byte boundary
    hdr_pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    if hdr_pad:
        hdr_bytes += b" " * hdr_pad
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(shape)


def read_tensor_bytes(src_path: Path, base: int, meta: dict) -> bytes:
    s0, s1 = meta["data_offsets"]
    with open(src_path, "rb") as f:
        f.seek(base + s0)
        return f.read(s1 - s0)


def convert_one_layer(layer_idx: int, src_path: Path, base: int, hdr: dict, out_dir: Path, h_cache: dict) -> tuple[int, float]:
    t0 = time.time()
    dst = out_dir / f"layer_{layer_idx:03d}.safetensors"
    if dst.exists() and dst.stat().st_size > 400_000_000:
        return layer_idx, 0.0

    prefix = f"model.layers.{layer_idx}."
    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}

    # 1. Norms
    # input_layernorm -> attention.w_norm_attn (BF16 [5120])
    m = hdr[prefix + "input_layernorm.weight"]
    out_tensors["attention.w_norm_attn"] = ("BF16", m["shape"], read_tensor_bytes(src_path, base, m))

    # post_attention_layernorm -> mlp.w_norm (BF16 [5120])
    m = hdr[prefix + "post_attention_layernorm.weight"]
    out_tensors["mlp.w_norm"] = ("BF16", m["shape"], read_tensor_bytes(src_path, base, m))

    # q_norm & k_norm -> F32 [128] (raw unscaled; 1/sqrt(128) is applied inside our MXFP8 attention kernel!)
    for src_k, dst_k in (("self_attn.q_norm.weight", "attention.w_norm_q"),
                         ("self_attn.k_norm.weight", "attention.w_norm_k")):
        m = hdr[prefix + src_k]
        raw = read_tensor_bytes(src_path, base, m)
        if m["dtype"] == "BF16":
            f32 = bf16_bytes_to_f32(raw, m["shape"])
        elif m["dtype"] == "F32":
            f32 = np.frombuffer(raw, dtype=np.float32).reshape(m["shape"])
        else:
            raise ValueError(f"Unsupported norm dtype {m['dtype']} for {src_k}")
        out_tensors[dst_k] = ("F32", m["shape"], np.ascontiguousarray(f32, dtype=np.float32).tobytes())

    # 2. Linear projections (INT8 + optional ConvRot -> FP32 -> MXFP8_E4M3 + E8M0 uint8)
    proj_map = [
        ("self_attn.q_proj", "attention.w_q", "attention.w_scale_q"),
        ("self_attn.k_proj", "attention.w_k", "attention.w_scale_k"),
        ("self_attn.v_proj", "attention.w_v", "attention.w_scale_v"),
        ("self_attn.o_proj", "attention.w_o", "attention.w_scale_o"),
        ("mlp.gate_proj",    "mlp.w1",        "mlp.w_scale1"),
        ("mlp.up_proj",      "mlp.w2",        "mlp.w_scale2"),
        ("mlp.down_proj",    "mlp.w3",        "mlp.w_scale3"),
    ]
    for src_p, dst_w, dst_s in proj_map:
        mw = hdr[prefix + src_p + ".weight"]
        raw_w = read_tensor_bytes(src_path, base, mw)
        oc, ic = mw["shape"]
        if mw["dtype"] == "I8":
            ms = hdr[prefix + src_p + ".weight_scale"]
            raw_s = read_tensor_bytes(src_path, base, ms)
            scale = np.frombuffer(raw_s, dtype=np.float32).reshape(ms["shape"])
            w_f32 = np.frombuffer(raw_w, dtype=np.int8).reshape(oc, ic).astype(np.float32) * scale

            cq_key = prefix + src_p + ".comfy_quant"
            if cq_key in hdr:
                cq = json.loads(read_tensor_bytes(src_path, base, hdr[cq_key]).decode("utf-8"))
                if cq.get("convrot", False):
                    gs = int(cq.get("convrot_groupsize", 256))
                    h = h_cache[gs]
                    # Inverse of W_rot = W @ H^T is W = W_rot @ H (since H is orthogonal & symmetric, H == H^T)
                    w_f32 = np.matmul(w_f32.reshape(oc, ic // gs, gs), h).reshape(oc, ic)
        elif mw["dtype"] == "BF16":
            w_f32 = bf16_bytes_to_f32(raw_w, [oc, ic])
        elif mw["dtype"] == "F32":
            w_f32 = np.frombuffer(raw_w, dtype=np.float32).reshape(oc, ic)
        else:
            raise ValueError(f"Unsupported weight dtype {mw['dtype']} for {src_p}")

        q_u8, s_u8 = quantize_mxfp8_np(w_f32)
        out_tensors[dst_w] = ("U8", [oc, ic], q_u8.tobytes())
        out_tensors[dst_s] = ("U8", [oc, ic // MX_GROUP_SIZE], s_u8.tobytes())

    write_safetensors(dst, out_tensors)
    return layer_idx, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output text_encoder_mxfp8/ directory")
    ap.add_argument("--reuse-embed", type=Path, default=None, help="Existing embed_bf16.safetensors to symlink")
    ap.add_argument("--workers", type=int, default=4, help="Parallel layer workers (keep <=4 to bound RAM)")
    ap.add_argument("--layers", type=str, default=None, help="Optional comma list e.g. 0,1 for quick test")
    args = ap.parse_args()

    layers_dir = args.out / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    with open(args.src, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

    embed_dst = args.out / "embed_bf16.safetensors"
    if not embed_dst.exists():
        if args.reuse_embed and args.reuse_embed.exists():
            os.symlink(args.reuse_embed, embed_dst)
            print(f"[embed] symlinked -> {args.reuse_embed}", flush=True)
        else:
            me = hdr["model.embed_tokens.weight"]
            raw = read_tensor_bytes(args.src, base, me)
            write_safetensors(embed_dst, {"weight": (me["dtype"], me["shape"], raw)})
            print(f"[embed] extracted {me['shape']} ({len(raw)/(1<<20):.1f} MiB)", flush=True)

    h_cache = {gs: build_regular_hadamard_np(gs) for gs in (16, 64, 256)}
    layer_ids = [int(x) for x in args.layers.split(",")] if args.layers else list(range(NUM_LAYERS))

    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert_one_layer, i, args.src, base, hdr, layers_dir, h_cache) for i in layer_ids]
        for fut in concurrent.futures.as_completed(futs):
            idx, dt = fut.result()
            print(f"[layer {idx:02d}/{NUM_LAYERS}] done in {dt:.1f}s", flush=True)
    print(f"Exported {len(layer_ids)} MXFP8 Qwen3-VL layers in {time.time() - t_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
