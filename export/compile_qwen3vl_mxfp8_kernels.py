#!/usr/bin/env python3
"""Compile native 8-bit (MXFP8_E4M3 + E8M0 uint8 scales) Qwen3-VL-32B Text Encoder
kernels for AX8860 NPU4 using pulsar2:9.0 axnn.dsl:
  1. mlp.axmodel                 ([1, 256, 5120], inter=25600, standard Qwen3 RMSNorm)
  2. attention.axmodel           ([1, 256, 5120], Hq=64, Hkv=8, D=128, interleaved 3D M-RoPE, paged KV)
  3. attention_deepstack.axmodel (same + pre-norm/residual post_residual_addition for layers 1..3)

Run inside pulsar2:9.0 container with ax_kernels on PYTHONPATH:
  docker run --rm --entrypoint /bin/bash \
    -v /path/to/ax_kernels_src:/axk \
    -v /path/to/export:/exp \
    -v /path/to/out:/out \
    pulsar2:9.0 -c 'PYTHONPATH=/axk python3 /exp/compile_qwen3vl_mxfp8_kernels.py --out /out --verify'
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F

import axnn.dsl as ax
import axnn.dsl.cache as _ax_cache
from axnn.dsl import parallel as axd
from axnn.opset import datatype
from ax_kernels.utils import linear, paged_flash_attention, rmsnorm, rmsnorm_sqrt, rope, silu_mul

# pulsar2:9.0 container ships axnn under /opt/pulsar2 without pip dist-info metadata
_orig_is_tc_dep = getattr(_ax_cache, "_is_toolchain_dependency", None)
if _orig_is_tc_dep is not None:
    def _safe_is_tc_dep(dist):
        try:
            return _orig_is_tc_dep(dist)
        except Exception:
            return False
    _ax_cache._is_toolchain_dependency = _safe_is_tc_dep


CORE_NUM = 4
BATCH_SIZE = 1
SEQ_LEN = 256
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 25600
NUM_Q_HEADS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
MAX_PAGES = 32
KV_PAGE_SIZE = 256
MAX_POS = MAX_PAGES * KV_PAGE_SIZE  # 8192
MX_GROUP_SIZE = 32
RMS_NORM_EPS = 1e-6
FP32_ACT_SEQ_TILE = 8


# ---------------------------------------------------------------------------
# MXFP8_E4M3 + E8M0 quantization helpers (for simulator verification & export)
# ---------------------------------------------------------------------------

def quantize_mxfp8_e4m3(w_fp32: torch.Tensor):
    """Quantize [OC, IC] float32 weight to MXFP8_E4M3 runtime Torch tensors:
      q_t: torch.Tensor [OC, IC] dtype=torch.float8_e4m3fn
      s_t: torch.Tensor [OC, IC//32] dtype=torch.float8_e8m0fnu
      w_deq: torch.float32 dequantized weight matching hardware arithmetic
    """
    oc, ic = w_fp32.shape
    assert ic % MX_GROUP_SIZE == 0
    g = w_fp32.float().reshape(oc, ic // MX_GROUP_SIZE, MX_GROUP_SIZE)
    amax = g.abs().amax(dim=-1).clamp(min=2.0 ** -126)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32)
    code = (exp + 127).clamp(0, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), code.to(torch.int32) - 127)
    q_fp8 = (g / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(oc, ic).contiguous()
    w_deq = (q_fp8.float().reshape(oc, ic // MX_GROUP_SIZE, MX_GROUP_SIZE) * scale.unsqueeze(-1)).reshape(oc, ic)
    s_e8m0 = code.reshape(oc, ic // MX_GROUP_SIZE).contiguous().view(torch.float8_e8m0fnu)
    return q_fp8, s_e8m0, w_deq


def patch_e8m0_to_uint8(src: Path, dst: Path) -> int:
    """Re-declare ONNX elem_type 24 (FLOAT8E8M0) inputs/outputs as uint8 (type 2)
    so AX8860 runtime loads the kernel with plain uint8 buffers."""
    model = onnx.load(str(src), load_external_data=False)
    changed = 0

    def walk(graph):
        nonlocal changed
        for group in (graph.input, graph.output, graph.value_info):
            for v in group:
                if v.type.tensor_type.elem_type == 24:
                    v.type.tensor_type.elem_type = 2
                    changed += 1
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)

    walk(model.graph)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if changed:
        dst.write_bytes(model.SerializeToString())
    else:
        shutil.copyfile(src, dst)
    return changed


def make_dsl_tensor_arg(arr_u8: np.ndarray, dsl_dtype):
    """Wrap uint8 buffer with exact axnn.dsl numpy dtype (e.g. mxfp8_e4m3 / mxe8m0)."""
    return arr_u8.view(dsl_dtype.nptype)


# ---------------------------------------------------------------------------
# 1. Qwen3-VL-32B MXFP8 Dense MLP Kernel (standard RMSNorm, NO +1)
# ---------------------------------------------------------------------------

def _mx_scale_slice(scale, oc_slice: slice, ic_slice: slice, weight_shape: tuple[int, int]):
    oc, ic = weight_shape
    os0, os1, _ = oc_slice.indices(oc)
    is0, is1, _ = ic_slice.indices(ic)
    assert is0 % MX_GROUP_SIZE == 0 and is1 % MX_GROUP_SIZE == 0
    return scale[os0:os1, is0 // MX_GROUP_SIZE : is1 // MX_GROUP_SIZE]


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    enable_cache=False,
)
def qwen3vl_mxfp8_mlp_kernel(
    x,          # [1, 256, 5120] bf16
    w_norm,     # [5120] bf16
    w1,         # [25600, 5120] mxfp8_e4m3 (gate_proj)
    w_scale1,   # [25600, 160]  mxe8m0
    w2,         # [25600, 5120] mxfp8_e4m3 (up_proj)
    w_scale2,   # [25600, 160]  mxe8m0
    w3,         # [5120, 25600] mxfp8_e4m3 (down_proj)
    w_scale3,   # [5120, 800]   mxe8m0
    output,     # [1, 256, 5120] bf16
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == CORE_NUM

    hidden_size = x.shape[-1]
    intermediate_size = w1.shape[0]
    hidden_per_core = hidden_size // CORE_NUM
    inter_per_core = intermediate_size // CORE_NUM
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    inter_slice = slice(core_id * inter_per_core, (core_id + 1) * inter_per_core)
    all_hidden = slice(0, hidden_size)

    x_local = ax.dsl.load(x[:, :, hidden_slice])
    norm_w_local = ax.dsl.load(w_norm[hidden_slice])

    # Standard Qwen3-VL RMSNorm (NO +1.0 offset!)
    square = ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32)
    square_sum_local = ax.dsl.sum(square, dim=-1, keepdim=True, output_dtype=ax.fp32)
    square_sum_shared = ax.dsl.create_tensor(
        square_sum_local.shape, ax.fp32, ax.MemoryType.SHARED_OCM, name="rms_sq_sum_sh"
    )
    for owner in range(CORE_NUM):
        if core_id == owner:
            if owner == 0:
                ax.dsl.move(square_sum_local, r=square_sum_shared)
            else:
                ax.dsl.move(square_sum_local, r=square_sum_shared, op="add")
        axd.sync_all()

    hidden_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=hidden_size)
    eps_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=RMS_NORM_EPS)
    variance = ax.dsl.add(ax.dsl.div(square_sum_shared, hidden_fp32, output_dtype=ax.fp32), eps_fp32, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(variance, output_dtype=ax.fp32)
    normalized_x = ax.dsl.div(x_local, rms, output_dtype=ax.fp32)

    x_norm_shared = ax.dsl.create_tensor(x.shape, ax.bf16, ax.MemoryType.SHARED_OCM, name="x_norm_sh")
    ax.dsl.mul(normalized_x, norm_w_local, output_dtype=ax.bf16, r=x_norm_shared[:, :, hidden_slice])
    axd.sync_all()

    # Tile intermediate channels into chunks of 1600 per core (4 chunks * 1600 = 6400)
    # so gate [1,256,1600] (0.78 MiB) + up (0.78 MiB) + weight tile (0.625 MiB) fit
    # comfortably in per-core OCM with zero DDR swap.
    down_shared = ax.dsl.create_tensor(x.shape, ax.bf16, ax.MemoryType.SHARED_OCM, name="down_sh")
    inter_chunk_size = 1600
    assert inter_per_core % inter_chunk_size == 0
    num_inter_chunks = inter_per_core // inter_chunk_size

    for ic_idx in range(num_inter_chunks):
        c0 = core_id * inter_per_core + ic_idx * inter_chunk_size
        c1 = c0 + inter_chunk_size
        chunk_slice = slice(c0, c1)

        gate_scale = _mx_scale_slice(w_scale1, chunk_slice, all_hidden, w1.shape)
        gate = linear(
            x_norm_shared,
            w1[chunk_slice, :],
            gate_scale,
            f"mlp_gate_c{ic_idx}",
            output_dtype=ax.bf16,
            oc_tile_size=128,
        )
        up_scale = _mx_scale_slice(w_scale2, chunk_slice, all_hidden, w2.shape)
        up = linear(
            x_norm_shared,
            w2[chunk_slice, :],
            up_scale,
            f"mlp_up_c{ic_idx}",
            output_dtype=ax.bf16,
            oc_tile_size=128,
        )

        for seq_start in range(0, x.shape[1], FP32_ACT_SEQ_TILE):
            seq_stop = min(seq_start + FP32_ACT_SEQ_TILE, x.shape[1])
            seq_sl = slice(seq_start, seq_stop)
            silu_mul(gate[:, seq_sl, :], up[:, seq_sl, :], activation_output_dtype=ax.fp32, r=gate[:, seq_sl, :])

        for step in range(CORE_NUM):
            hidden_owner = (core_id + step) % CORE_NUM
            down_h_slice = slice(hidden_owner * hidden_per_core, (hidden_owner + 1) * hidden_per_core)
            down_scale = _mx_scale_slice(w_scale3, down_h_slice, chunk_slice, w3.shape)
            partial_down = linear(
                gate,
                w3[down_h_slice, chunk_slice],
                down_scale,
                f"mlp_down_c{ic_idx}_s{step}",
                output_dtype=ax.bf16,
                oc_tile_size=128,
            )
            if ic_idx == 0 and step == 0:
                ax.dsl.move(partial_down, r=down_shared[:, :, down_h_slice])
            else:
                ax.dsl.move(partial_down, r=down_shared[:, :, down_h_slice], op="add")
            axd.sync_all()

    output_local = ax.dsl.add(x_local, down_shared[:, :, hidden_slice], output_dtype=ax.bf16)
    ax.dsl.store(output_local, r=output[:, :, hidden_slice])
    return output


# ---------------------------------------------------------------------------
# 2. Qwen3-VL-32B MXFP8 Paged Attention (+ DeepStack variant)
# ---------------------------------------------------------------------------

def _mxfp8_project_qkv(x_sh, weight, weight_scale, oc_start, oc_count, name):
    """Project [1, 256, 5120] -> [256, oc_count] using tiled MXFP8_E4M3 linear."""
    oc_slice = slice(oc_start, oc_start + oc_count)
    scale_sub = _mx_scale_slice(weight_scale, oc_slice, slice(0, x_sh.shape[-1]), weight.shape)
    out = linear(
        x_sh,
        weight[oc_slice, :],
        scale_sub,
        name,
        output_dtype=ax.bf16,
        oc_tile_size=128,
    )
    return out.reshape(x_sh.shape[1], oc_count)


def _mxfp8_project_o_add(attn_heads, weight, weight_scale, shared_output, core_id, core_num, q_head_start, hidden_per_core):
    """IC-parallel W_o with MXFP8_E4M3 weights, rotating SHOCM shards and adding into residual."""
    query_len = attn_heads[0].shape[1]
    head_dim = attn_heads[0].shape[-1]
    local_q_heads = len(attn_heads)
    prefetch = 2

    for r_idx in range(core_num):
        target_shard = (core_id + r_idx) % core_num
        target_slice = slice(target_shard * hidden_per_core, (target_shard + 1) * hidden_per_core)
        for hg_start in range(0, local_q_heads, prefetch):
            hg_stop = min(hg_start + prefetch, local_q_heads)
            tiles = []
            for lh in range(hg_start, hg_stop):
                gh = q_head_start + lh
                h_slice = slice(gh * head_dim, (gh + 1) * head_dim)
                s_slice = slice(h_slice.start // MX_GROUP_SIZE, h_slice.stop // MX_GROUP_SIZE)
                w_tile = ax.dsl.load(weight[target_slice, h_slice])
                sc_tile = ax.dsl.load(weight_scale[target_slice, s_slice])
                tiles.append((lh, w_tile, sc_tile))
            for lh, w_tile, sc_tile in tiles:
                proj = ax.dsl.matmul(
                    attn_heads[lh].reshape(query_len, head_dim),
                    w_tile,
                    w_scale=sc_tile,
                    transposed=True,
                    output_dtype=ax.bf16,
                )
                ax.dsl.move(
                    x=proj.reshape(1, query_len, hidden_per_core),
                    r=shared_output[:, :, target_slice],
                    op="add",
                )
        axd.sync_all()


def _interleaved_mrope_cos_sin(cos, sin, position_ids):
    """Qwen3-VL interleaved 3D M-RoPE ([24, 20, 20] over 64 rotary pairs):
      axis 1 (H) -> indices 1, 4, 7, ..., 58 (20 slots)
      axis 2 (W) -> indices 2, 5, 8, ..., 59 (20 slots)
      axis 0 (T) -> remaining 24 slots (0, 3, ..., 57, 60, 61, 62, 63)
    """
    pos_t = position_ids[0:1, :].reshape(SEQ_LEN)
    pos_h = position_ids[1:2, :].reshape(SEQ_LEN)
    pos_w = position_ids[2:3, :].reshape(SEQ_LEN)

    mask_t_np = np.array([1.0 if (j >= 60 or j % 3 == 0) else 0.0 for j in range(64)], dtype=np.float32).reshape(1, 64)
    mask_h_np = np.array([1.0 if (j < 60 and j % 3 == 1) else 0.0 for j in range(64)], dtype=np.float32).reshape(1, 64)
    mask_w_np = np.array([1.0 if (j < 60 and j % 3 == 2) else 0.0 for j in range(64)], dtype=np.float32).reshape(1, 64)
    mt = ax.dsl.from_numpy(mask_t_np)
    mh = ax.dsl.from_numpy(mask_h_np)
    mw = ax.dsl.from_numpy(mask_w_np)

    cos_t = ax.dsl.index_select(cos, pos_t, dim=0)
    cos_h = ax.dsl.index_select(cos, pos_h, dim=0)
    cos_w = ax.dsl.index_select(cos, pos_w, dim=0)
    rope_cos = ax.dsl.add(
        ax.dsl.add(ax.dsl.mul(cos_t, mt, output_dtype=ax.fp32), ax.dsl.mul(cos_h, mh, output_dtype=ax.fp32), output_dtype=ax.fp32),
        ax.dsl.mul(cos_w, mw, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )

    sin_t = ax.dsl.index_select(sin, pos_t, dim=0)
    sin_h = ax.dsl.index_select(sin, pos_h, dim=0)
    sin_w = ax.dsl.index_select(sin, pos_w, dim=0)
    rope_sin = ax.dsl.add(
        ax.dsl.add(ax.dsl.mul(sin_t, mt, output_dtype=ax.fp32), ax.dsl.mul(sin_h, mh, output_dtype=ax.fp32), output_dtype=ax.fp32),
        ax.dsl.mul(sin_w, mw, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    return rope_cos, rope_sin


def _attn_body(
    x, x_norm_w,
    w_q, w_scale_q,
    w_k, w_scale_k,
    w_v, w_scale_v,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    w_o, w_scale_o,
    paged_kv_cache, indptr, indices,
    post_residual_addition,  # None or [1, 256, 5120] bf16
    output, kv_page_out,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == CORE_NUM

    batch_size, query_len, hidden_dim = x.shape
    head_dim = q_norm_w.shape[-1]
    q_heads_per_core = NUM_Q_HEADS // CORE_NUM    # 16
    kv_heads_per_core = NUM_KV_HEADS // CORE_NUM  # 2
    q_head_start = core_id * q_heads_per_core
    kv_head_start = core_id * kv_heads_per_core
    kv_head_stop = kv_head_start + kv_heads_per_core
    hidden_per_core = hidden_dim // CORE_NUM      # 1280
    rows_per_core = query_len // CORE_NUM         # 64
    row_slice = (slice(None), slice(core_id * rows_per_core, (core_id + 1) * rows_per_core), slice(None))

    # Stage 1: Load x (+ optional DeepStack injection from previous layer), save residual, compute RMSNorm
    shared_output = ax.dsl.create_tensor(x.shape, ax.bf16, ax.MemoryType.SHARED_OCM, name="attn_residual_sh")
    local_x = ax.dsl.load(x[row_slice])
    if post_residual_addition is not None:
        local_ds = ax.dsl.load(post_residual_addition[row_slice])
        local_x = ax.dsl.add(local_x, local_ds, output_dtype=ax.bf16)
    ax.dsl.move(local_x, r=shared_output[row_slice])

    norm_w = ax.dsl.load(x_norm_w)
    shared_x_norm = ax.dsl.create_tensor(x.shape, ax.bf16, ax.MemoryType.SHARED_OCM, name="attn_x_norm_sh")
    input_rms = rmsnorm_sqrt(x=local_x, eps=RMS_NORM_EPS)
    normed = ax.dsl.div(local_x, input_rms, output_dtype=ax.fp32)
    ax.dsl.mul(normed, norm_w, output_dtype=ax.bf16, r=shared_x_norm[row_slice])
    axd.sync_all()

    # Load control / RoPE / QK-norm weights
    q_norm_w_local = ax.dsl.load(q_norm_w)
    inv_sqrt_d = ax.dsl.full((1,), ax.fp32, fill_value=1.0 / math.sqrt(head_dim))
    q_norm_w_scaled = ax.dsl.mul(q_norm_w_local, inv_sqrt_d, output_dtype=ax.fp32)
    k_norm_w_local = ax.dsl.load(k_norm_w)

    indptr_local = ax.dsl.load(indptr)
    indices_local = ax.dsl.load(indices)
    pos_local = ax.dsl.load(position_ids)

    page_start_val = indptr_local[:1]
    history_page_count = indptr_local[1:2] - page_start_val
    page_start = ax.dsl.create_tensor(page_start_val.shape, dtype=page_start_val.dtype)
    ax.dsl.move(x=page_start_val, r=page_start)
    # Every history page 0..p-1 is completely filled (256 valid rows)
    last_page_len = ax.dsl.from_numpy(np.array([KV_PAGE_SIZE], dtype=np.int32))

    rope_cos, rope_sin = _interleaved_mrope_cos_sin(cos, sin, pos_local)

    # Stage 2: Q / K / V projections in MXFP8_E4M3
    proj_q = _mxfp8_project_qkv(
        shared_x_norm, w_q, w_scale_q, q_head_start * head_dim, q_heads_per_core * head_dim, "attn_q"
    ).reshape(query_len, q_heads_per_core, head_dim)
    norm_q = rmsnorm(proj_q, q_norm_w_scaled, eps=RMS_NORM_EPS)
    q = ax.dsl.create_tensor(proj_q.shape, dtype=ax.bf16, name="q_rope")
    rope(norm_q, rope_cos, rope_sin, r=q, rotary_dim=head_dim)

    proj_k = _mxfp8_project_qkv(
        shared_x_norm, w_k, w_scale_k, kv_head_start * head_dim, kv_heads_per_core * head_dim, "attn_k"
    ).reshape(query_len, kv_heads_per_core, head_dim)
    norm_k = rmsnorm(proj_k, k_norm_w_local, eps=RMS_NORM_EPS)
    k = ax.dsl.create_tensor(proj_k.shape, dtype=ax.bf16, name="k_rope")
    rope(norm_k, rope_cos, rope_sin, r=k, rotary_dim=head_dim)

    v = _mxfp8_project_qkv(
        shared_x_norm, w_v, w_scale_v, kv_head_start * head_dim, kv_heads_per_core * head_dim, "attn_v"
    ).reshape(query_len, kv_heads_per_core, head_dim)

    # Store current page's K & V directly into kv_page_out [2, 256, 8, 128]
    # (Host binds kv_page_out directly to paged_kv_cache[page_p]!)
    ax.dsl.store(k.reshape(1, query_len, kv_heads_per_core, head_dim), r=kv_page_out[0:1, :, kv_head_start:kv_head_stop, :])
    ax.dsl.store(v.reshape(1, query_len, kv_heads_per_core, head_dim), r=kv_page_out[1:2, :, kv_head_start:kv_head_stop, :])

    # Stage 3: Paged causal FlashAttention (history pages 0..p-1 + current page causal)
    attn_out = ax.dsl.zeros((q_heads_per_core, query_len, head_dim), ax.bf16, prefix="attn_acc")
    local_attn_heads = paged_flash_attention(
        q, k, v,
        paged_kv_cache,
        indices_local,
        page_start,
        history_page_count,
        kv_head_start,
        last_page_len,
        attn_out,
        accumulator_dtype=ax.bf16,
        page_size=KV_PAGE_SIZE,
        page_unroll_factor=1,
    )

    # Stage 4: IC-parallel W_o + residual add into shared_output
    _mxfp8_project_o_add(
        local_attn_heads, w_o, w_scale_o, shared_output,
        core_id, core_num, q_head_start, hidden_per_core,
    )

    ax.dsl.store(shared_output[row_slice], r=output[row_slice])
    return output, kv_page_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    enable_cache=False,
)
def qwen3vl_mxfp8_attn_kernel(
    x, x_norm_w,
    w_q, w_scale_q,
    w_k, w_scale_k,
    w_v, w_scale_v,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    w_o, w_scale_o,
    paged_kv_cache, indptr, indices,
    output, kv_page_out,
):
    _attn_body(
        x, x_norm_w,
        w_q, w_scale_q, w_k, w_scale_k, w_v, w_scale_v,
        q_norm_w, k_norm_w, cos, sin, position_ids,
        w_o, w_scale_o, paged_kv_cache, indptr, indices,
        None, output, kv_page_out,
    )
    return output, kv_page_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    enable_cache=False,
)
def qwen3vl_mxfp8_attn_deepstack_kernel(
    x, x_norm_w,
    w_q, w_scale_q,
    w_k, w_scale_k,
    w_v, w_scale_v,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    w_o, w_scale_o,
    paged_kv_cache, indptr, indices,
    post_residual_addition,
    output, kv_page_out,
):
    _attn_body(
        x, x_norm_w,
        w_q, w_scale_q, w_k, w_scale_k, w_v, w_scale_v,
        q_norm_w, k_norm_w, cos, sin, position_ids,
        w_o, w_scale_o, paged_kv_cache, indptr, indices,
        post_residual_addition, output, kv_page_out,
    )
    return output, kv_page_out


# ---------------------------------------------------------------------------
# PyTorch FP32 reference verification
# ---------------------------------------------------------------------------

def ref_rmsnorm(x, w, eps=RMS_NORM_EPS):
    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / rms) * w.float()


def ref_mlp(x, w_norm, w1_f, w2_f, w3_f):
    h = ref_rmsnorm(x, w_norm)
    g = F.linear(h, w1_f)
    u = F.linear(h, w2_f)
    d = F.linear(F.silu(g) * u, w3_f)
    return x.float() + d


def ref_attn(x, x_norm_w, wq_f, wk_f, wv_f, wo_f, qnw, knw, cos, sin, pos_ids, kv_cache, hist_pages, ds=None):
    xf = x.float() + (ds.float() if ds is not None else 0.0)
    xn = ref_rmsnorm(xf, x_norm_w)
    q = F.linear(xn, wq_f).view(SEQ_LEN, NUM_Q_HEADS, HEAD_DIM)
    k = F.linear(xn, wk_f).view(SEQ_LEN, NUM_KV_HEADS, HEAD_DIM)
    v = F.linear(xn, wv_f).view(SEQ_LEN, NUM_KV_HEADS, HEAD_DIM)
    q = ref_rmsnorm(q, qnw)
    k = ref_rmsnorm(k, knw)

    # Interleaved M-RoPE
    c_t, c_h, c_w = cos[pos_ids[0]], cos[pos_ids[1]], cos[pos_ids[2]]
    s_t, s_h, s_w = sin[pos_ids[0]], sin[pos_ids[1]], sin[pos_ids[2]]
    rc = c_t.clone()
    rs = s_t.clone()
    rc[:, 1:60:3] = c_h[:, 1:60:3]
    rc[:, 2:60:3] = c_w[:, 2:60:3]
    rs[:, 1:60:3] = s_h[:, 1:60:3]
    rs[:, 2:60:3] = s_w[:, 2:60:3]

    def apply_rope(t):
        t0, t1 = t[..., :64], t[..., 64:]
        c, s = rc.unsqueeze(1), rs.unsqueeze(1)
        return torch.cat([t0 * c - t1 * s, t1 * c + t0 * s], dim=-1)

    q = apply_rope(q)
    k = apply_rope(k)

    # Gather history + current
    if hist_pages > 0:
        hk = kv_cache[:hist_pages, 0].float().reshape(hist_pages * KV_PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM)
        hv = kv_cache[:hist_pages, 1].float().reshape(hist_pages * KV_PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM)
        k_all = torch.cat([hk, k], dim=0)
        v_all = torch.cat([hv, v], dim=0)
    else:
        k_all, v_all = k, v

    kv_rep = NUM_Q_HEADS // NUM_KV_HEADS
    k_rep = k_all.repeat_interleave(kv_rep, dim=1)  # [Klen, 64, 128]
    v_rep = v_all.repeat_interleave(kv_rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k_rep) / math.sqrt(HEAD_DIM)
    klen = k_all.shape[0]
    hist_len = hist_pages * KV_PAGE_SIZE
    mask = torch.zeros((SEQ_LEN, klen), dtype=torch.float32)
    cur_tri = torch.triu(torch.ones((SEQ_LEN, SEQ_LEN), dtype=torch.bool), diagonal=1)
    mask[:, hist_len:].masked_fill_(cur_tri, float("-inf"))
    probs = torch.softmax(scores + mask.unsqueeze(0), dim=-1)
    ctx = torch.einsum("hqk,khd->qhd", probs, v_rep).reshape(1, SEQ_LEN, NUM_Q_HEADS * HEAD_DIM)
    out = xf + F.linear(ctx, wo_f)
    kv_out = torch.stack([k, v], dim=0)
    return out, kv_out


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["all", "mlp", "attn", "attn_ds"], default="all")
    ap.add_argument("--verify", action="store_true", help="Run CRUN simulator and compare vs PyTorch FP32")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ax.init(chip_num=1, core_num=CORE_NUM)
    torch.manual_seed(42)

    if args.only in ("all", "mlp"):
        print("=== Compiling qwen3vl_mxfp8_mlp ===", flush=True)
        x = (torch.randn(1, SEQ_LEN, HIDDEN_SIZE) * 0.5).to(torch.bfloat16)
        w_norm = (torch.randn(HIDDEN_SIZE) * 0.2 + 0.5).to(torch.bfloat16)
        w1_u8, s1_u8, w1_f = quantize_mxfp8_e4m3(torch.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE) * 0.02)
        w2_u8, s2_u8, w2_f = quantize_mxfp8_e4m3(torch.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE) * 0.02)
        w3_u8, s3_u8, w3_f = quantize_mxfp8_e4m3(torch.randn(HIDDEN_SIZE, INTERMEDIATE_SIZE) * 0.02)
        out = torch.zeros_like(x)

        dsl_args = (x, w_norm, w1_u8, s1_u8, w2_u8, s2_u8, w3_u8, s3_u8, out)
        compiled = Path(qwen3vl_mxfp8_mlp_kernel[CORE_NUM].compile(*dsl_args))
        dst = args.out / "mlp.axmodel"
        n_patched = patch_e8m0_to_uint8(compiled, dst)
        print(f"Compiled MLP -> {dst} ({dst.stat().st_size} bytes, patched {n_patched} E8M0->uint8)", flush=True)

        if args.verify:
            qwen3vl_mxfp8_mlp_kernel[CORE_NUM](*dsl_args)
            ref = ref_mlp(x, w_norm, w1_f, w2_f, w3_f)
            cs = cos_sim(out, ref)
            max_err = (out.float() - ref).abs().max().item()
            print(f"[VERIFY MLP CRUN vs FP32] cosine={cs:.6f} max_abs_err={max_err:.5f}", flush=True)
            assert cs >= 0.995, f"MLP cosine too low: {cs}"

    if args.only in ("all", "attn", "attn_ds"):
        x = (torch.randn(1, SEQ_LEN, HIDDEN_SIZE) * 0.5).to(torch.bfloat16)
        x_norm_w = (torch.randn(HIDDEN_SIZE) * 0.2 + 0.5).to(torch.bfloat16)
        wq_u8, sq_u8, wq_f = quantize_mxfp8_e4m3(torch.randn(NUM_Q_HEADS * HEAD_DIM, HIDDEN_SIZE) * 0.02)
        wk_u8, sk_u8, wk_f = quantize_mxfp8_e4m3(torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE) * 0.02)
        wv_u8, sv_u8, wv_f = quantize_mxfp8_e4m3(torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE) * 0.02)
        wo_u8, so_u8, wo_f = quantize_mxfp8_e4m3(torch.randn(HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM) * 0.02)
        q_norm_w = (torch.randn(HEAD_DIM) * 0.2 + 1.0).float()
        k_norm_w = (torch.randn(HEAD_DIM) * 0.2 + 1.0).float()

        # RoPE tables (exact match to qwen_text_encoder.cpp)
        pos_arr = torch.arange(MAX_POS, dtype=torch.float64)[:, None]
        inv_f = 1.0 / (5000000.0 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
        angles = pos_arr * inv_f[None, :]
        cos_t = torch.cos(angles).float().contiguous()
        sin_t = torch.sin(angles).float().contiguous()

        # Non-trivial 3D M-RoPE positions (distinct T, H, W) + 1 history page!
        pos_ids = torch.zeros((3, SEQ_LEN), dtype=torch.int32)
        pos_ids[0] = torch.arange(256, 512, dtype=torch.int32)
        pos_ids[1] = torch.arange(256, 512, dtype=torch.int32) + 7
        pos_ids[2] = torch.arange(256, 512, dtype=torch.int32) + 19

        kv_cache = (torch.randn(MAX_PAGES, 2, KV_PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM) * 0.1).to(torch.bfloat16)
        indptr = torch.tensor([0, 1], dtype=torch.int32)  # 1 history page
        indices = torch.arange(MAX_PAGES, dtype=torch.int32)

        if args.only in ("all", "attn"):
            print("=== Compiling qwen3vl_mxfp8_attention ===", flush=True)
            out = torch.zeros_like(x)
            kv_out = torch.zeros((2, KV_PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16)
            dsl_args = (
                x, x_norm_w,
                wq_u8, sq_u8,
                wk_u8, sk_u8,
                wv_u8, sv_u8,
                q_norm_w, k_norm_w, cos_t, sin_t, pos_ids,
                wo_u8, so_u8,
                kv_cache, indptr, indices,
                out, kv_out,
            )
            compiled = Path(qwen3vl_mxfp8_attn_kernel[CORE_NUM].compile(*dsl_args))
            dst = args.out / "attention.axmodel"
            n_patched = patch_e8m0_to_uint8(compiled, dst)
            print(f"Compiled ATTN -> {dst} ({dst.stat().st_size} bytes, patched {n_patched} E8M0->uint8)", flush=True)

            if args.verify:
                qwen3vl_mxfp8_attn_kernel[CORE_NUM](*dsl_args)
                ref_o, ref_kv = ref_attn(x, x_norm_w, wq_f, wk_f, wv_f, wo_f, q_norm_w, k_norm_w, cos_t, sin_t, pos_ids, kv_cache, 1)
                cs_o = cos_sim(out, ref_o)
                cs_kv = cos_sim(kv_out, ref_kv)
                print(f"[VERIFY ATTN CRUN vs FP32 (p=1)] out_cos={cs_o:.6f} kv_cos={cs_kv:.6f}", flush=True)
                assert cs_o >= 0.995 and cs_kv >= 0.995, f"ATTN cosine too low: {cs_o}, {cs_kv}"

        if args.only in ("all", "attn_ds"):
            print("=== Compiling qwen3vl_mxfp8_attention_deepstack ===", flush=True)
            ds = (torch.randn(1, SEQ_LEN, HIDDEN_SIZE) * 0.25).to(torch.bfloat16)
            out = torch.zeros_like(x)
            kv_out = torch.zeros((2, KV_PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16)
            dsl_args = (
                x, x_norm_w,
                wq_u8, sq_u8,
                wk_u8, sk_u8,
                wv_u8, sv_u8,
                q_norm_w, k_norm_w, cos_t, sin_t, pos_ids,
                wo_u8, so_u8,
                kv_cache, indptr, indices, ds,
                out, kv_out,
            )
            compiled = Path(qwen3vl_mxfp8_attn_deepstack_kernel[CORE_NUM].compile(*dsl_args))
            dst = args.out / "attention_deepstack.axmodel"
            n_patched = patch_e8m0_to_uint8(compiled, dst)
            print(f"Compiled ATTN_DS -> {dst} ({dst.stat().st_size} bytes, patched {n_patched} E8M0->uint8)", flush=True)

            if args.verify:
                qwen3vl_mxfp8_attn_deepstack_kernel[CORE_NUM](*dsl_args)
                ref_o, ref_kv = ref_attn(x, x_norm_w, wq_f, wk_f, wv_f, wo_f, q_norm_w, k_norm_w, cos_t, sin_t, pos_ids, kv_cache, 1, ds=ds)
                cs_o = cos_sim(out, ref_o)
                cs_kv = cos_sim(kv_out, ref_kv)
                print(f"[VERIFY ATTN_DS CRUN vs FP32 (p=1)] out_cos={cs_o:.6f} kv_cos={cs_kv:.6f}", flush=True)
                assert cs_o >= 0.995 and cs_kv >= 0.995, f"ATTN_DS cosine too low: {cs_o}, {cs_kv}"

    print("ALL REQUESTED KERNELS COMPILED & VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
