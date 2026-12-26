#!/usr/bin/env python3
"""Extract official Ref2VA AdaLN projections via HTTP Range GET (no 20 GiB full download needed)
and build exact b25-49 / b20-49 / b30-49 / full Ref2VA AdaLN safetensors overlays.

Reference: smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models proved that FL2VA and Ref2VA share
virtually identical (cos >= 0.9997) QKV/OUT/MLP/norm/refiner weights, and the multimodal
reference pathway lives in blocks.{start..49}.adaln_proj.linear.{weight,bias}.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_REF2VA_URL = (
    "https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/"
    "diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
)


def f16_to_bf16_u16(raw: bytes) -> np.ndarray:
    f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    u = np.ascontiguousarray(f32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def to_bf16_u16(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return np.frombuffer(raw, dtype=np.uint16).copy()
    if dtype == "F16":
        return f16_to_bf16_u16(raw)
    if dtype == "F32":
        f32 = np.frombuffer(raw, dtype=np.float32)
        u = np.ascontiguousarray(f32).view(np.uint32).astype(np.uint64)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return u.astype(np.uint16)
    raise ValueError(f"Unsupported dtype {dtype}")


def save_safetensors_bf16(path: Path, tensors: dict[str, tuple[list[int], np.ndarray]]) -> None:
    hdr = {}
    off = 0
    order = sorted(tensors.keys())
    for k in order:
        shape, arr = tensors[k]
        nb = arr.nbytes
        hdr[k] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    js = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-(8 + len(js))) % 8
    js += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for k in order:
            f.write(tensors[k][1].tobytes())


def fetch_range(url: str, start: int, end: int) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != (end - start + 1):
                raise IOError(f"short range read {len(data)} != {end - start + 1}")
            return data
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_REF2VA_URL)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    buf = fetch_range(args.url, 0, 262143)
    hlen = struct.unpack("<Q", buf[:8])[0]
    if 8 + hlen > len(buf):
        buf = fetch_range(args.url, 0, 8 + hlen - 1)
    hdr = json.loads(buf[8 : 8 + hlen].decode("utf-8"))
    hdr.pop("__metadata__", None)
    base = 8 + hlen

    want = []
    for k in sorted(hdr.keys()):
        if ".adaln_proj.linear." in k:
            want.append(k)
    print(f"Found {len(want)} AdaLN tensors in Ref2VA header", flush=True)

    def dl_one(k: str):
        info = hdr[k]
        s, e = base + info["data_offsets"][0], base + info["data_offsets"][1] - 1
        raw = fetch_range(args.url, s, e)
        arr = to_bf16_u16(raw, info["dtype"])
        return k, info["shape"], arr

    all_tensors: dict[str, tuple[list[int], np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, shape, arr in ex.map(dl_one, want):
            all_tensors[k] = (shape, arr)

    out_dir = Path(args.out_dir)
    save_safetensors_bf16(out_dir / "ref2va_adaln_all.safetensors", all_tensors)

    for start_blk in (25, 20, 30):
        sub = {
            k: v
            for k, v in all_tensors.items()
            if k.startswith("blocks.") and int(k.split(".")[1]) >= start_blk
        }
        p = out_dir / f"hybrid_b{start_blk}_49_adaln.safetensors"
        save_safetensors_bf16(p, sub)
        print(f"Saved {p} ({len(sub)} tensors, {p.stat().st_size/1048576:.1f} MiB)", flush=True)

    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
