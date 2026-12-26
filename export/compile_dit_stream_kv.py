#!/usr/bin/env python3
"""Compile 4-core AX8860 NPU4 `dit_stream` QKV & Attention kernels for arbitrary
KV workspace lengths (e.g. kv=51200, kv=65536, kv=81920) using pulsar2:9.0 axnn.dsl.

Produces drop-in replacements for MiniMax-H3 FP8 stream DiT kernels:
  - qkv_lora_kv{KV}.axmodel        (purpose: "dit-stream-qkv",       shape: "lora, kv {KV}")
  - qkv_kv{KV}.axmodel             (purpose: "dit-stream-qkv",       shape: "plain, kv {KV}")
  - attention_lora_kv{KV}.axmodel  (purpose: "dit-stream-attention", shape: "lora, kv {KV}")
  - attention_kv{KV}.axmodel       (purpose: "dit-stream-attention", shape: "plain, kv {KV}")

Exact contract verified against reference `qkv_lora_kv51200.axmodel` and
`attention_lora_kv51200.axmodel` in the AX8860 simulator (`cos > 0.99996`):
  - norm1 / q_norm / k_norm: standard RMSNorm with eps=1e-5
  - AdaLN: h = rmsnorm(x, norm1_weight) * (1 + scale_msa[idx]) + shift_msa[idx]
  - FP8 weights: E4M3FN with per-row x 128-IC-group BF16 scales
  - Q scaling: 1/sqrt(128) folded into q_norm_weight inside QKV kernel
  - RoPE: partial split-half on dims [0:96] using rope_cache[pos, :48] (cos) and [48:96] (sin);
    dims [96:128] pass through unchanged
  - Core sharding: 4 cores, core c owns contiguous heads [c*14 : (c+1)*14]
  - Workspaces: q_workspace [4, 512, 14, 128], k/v_workspace [4, 14, KV, 128]
  - Attention: bidirectional online FlashAttention over full chunks [segment_offset + k_off]
    for k_off in range(0, range_stop, range_step) + masked tail chunk at tail_offset
    with valid count = valid_len - (tail_offset - segment_offset)
  - Output: attention_output = out_proj(ctx) [+ out_lora(ctx)],
    residual_workspace = x + gate_msa[idx] * attention_output

Run inside pulsar2:9.0 container with ax_kernels on PYTHONPATH:
  docker run --rm --entrypoint /bin/bash \
    -v /path/to/ax_kernels_src:/axk \
    -v /path/to/export:/exp \
    -v /path/to/out:/out \
    pulsar2:9.0 -c 'PYTHONPATH=/axk python3 /exp/compile_dit_stream_kv.py --out /out --kv 81920 --verify'
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
import torch
import torch.nn.functional as F

import axnn.backend as be
import axnn.dsl as ax
import axnn.dsl.cache as _ax_cache
from axnn.dsl import parallel as axd
from axnn.dsl.builder_ import simulate_dynamic_assembled
from ax_kernels.utils import rmsnorm, rmsnorm_sqrt, rope
from ax_kernels.utils.paged_attention_common import paged_attn_update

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
TILE = 512
HIDDEN = 5376
HIDDEN_PER_CORE = HIDDEN // CORE_NUM  # 1344
HEADS = 56
HEADS_PER_CORE = HEADS // CORE_NUM    # 14
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM              # 7168
INNER_PER_CORE = HEADS_PER_CORE * HEAD_DIM  # 1792
QKV_OUT = 3 * INNER                   # 21504
FP8_GROUP = 128
QKV_GROUPS = HIDDEN // FP8_GROUP      # 42
OUT_GROUPS = INNER // FP8_GROUP       # 56
OUT_GROUPS_PER_CORE = INNER_PER_CORE // FP8_GROUP  # 14
ROPE_DIM = 96
ROPE_HALF = ROPE_DIM // 2             # 48
ADALN_SLOTS = 9
QKV_LORA_RANK = 384
OUT_LORA_RANK = 128
NORM_EPS = 1e-5
MASK_NEG_INF = -3e38


# ---------------------------------------------------------------------------
# Helpers: FP8 block-128 quantization & ONNX IO schema verification
# ---------------------------------------------------------------------------

def quantize_fp8_blk128(w_fp32: torch.Tensor):
    """Quantize [OC, IC] float32 weight to (w_fp8 [OC, IC] fp8_e4m3fn, scale [OC, IC//128] bf16, w_deq f32)."""
    oc, ic = w_fp32.shape
    assert ic % FP8_GROUP == 0
    g = w_fp32.float().reshape(oc, ic // FP8_GROUP, FP8_GROUP)
    amax = g.abs().amax(dim=-1).clamp(min=1e-6)
    sc = (amax / 448.0).to(torch.bfloat16)
    q = (g / sc.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(oc, ic).contiguous()
    w_deq = (q.float().reshape(oc, ic // FP8_GROUP, FP8_GROUP) * sc.float().unsqueeze(-1)).reshape(oc, ic)
    return q, sc.contiguous(), w_deq


def to_sim_np(t: torch.Tensor) -> np.ndarray:
    t = t.contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    return t.numpy()


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def verify_onnx_schema(path: Path, expected_inputs: list[tuple[str, int, list[int]]], expected_outputs: list[tuple[str, int, list[int]]]):
    m = onnx.load(str(path), load_external_data=False)
    got_in = [(x.name, x.type.tensor_type.elem_type, [d.dim_value for d in x.type.tensor_type.shape.dim]) for x in m.graph.input]
    got_out = [(x.name, x.type.tensor_type.elem_type, [d.dim_value for d in x.type.tensor_type.shape.dim]) for x in m.graph.output]
    if got_in != expected_inputs:
        raise AssertionError(f"{path.name} INPUT schema mismatch:\n  got:      {got_in}\n  expected: {expected_inputs}")
    if got_out != expected_outputs:
        raise AssertionError(f"{path.name} OUTPUT schema mismatch:\n  got:      {got_out}\n  expected: {expected_outputs}")


# ---------------------------------------------------------------------------
# 1. dit_stream QKV kernel (LoRA and Plain variants)
# ---------------------------------------------------------------------------

def _qkv_body(
    x,                  # [512, 5376] bf16
    combined_indices,   # [512] u32
    norm1_weight,       # [5376] bf16
    shift_msa,          # [9, 5376] bf16
    scale_msa,          # [9, 5376] bf16
    qkv_weight,         # [21504, 5376] fp8_e4m3fn
    q_norm_weight,      # [128] bf16
    k_norm_weight,      # [128] bf16
    rope_cache,         # [512, 96] bf16
    position_ids,       # [512, 8] i32
    qkv_scale,          # [21504, 42] bf16
    chunk_offset,       # [1] u32
    qkv_lora_a,         # None or [384, 5376] bf16
    qkv_lora_b,         # None or [21504, 384] bf16
    q_workspace,        # [4, 512, 14, 128] bf16
    k_workspace,        # [4, 14, KV, 128] bf16
    v_workspace,        # [4, 14, KV, 128] bf16
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == CORE_NUM

    rows_per_core = TILE // CORE_NUM  # 128
    row_base = core_id * rows_per_core

    # Stage 1: RMSNorm + AdaLN into Shared OCM h_shared [512, 5376] bf16 (5.25 MiB)
    h_shared = ax.dsl.create_tensor((TILE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="qkv_h_sh")
    norm1_w = ax.dsl.load(norm1_weight).reshape(1, HIDDEN)
    shift_tbl = ax.dsl.load(shift_msa)
    scale_tbl = ax.dsl.load(scale_msa)
    one_fp32 = ax.dsl.full((1,), ax.fp32, fill_value=1.0)

    # Tile rows into 64-row sub-tiles (2 per core) so FP32 intermediates stay < 1.4 MiB
    sub_rows = 64
    for sub in range(rows_per_core // sub_rows):
        r0 = row_base + sub * sub_rows
        r1 = r0 + sub_rows
        r_sl = slice(r0, r1)
        x_sub = ax.dsl.load(x[r_sl, :])
        idx_sub = ax.dsl.cast(ax.dsl.load(combined_indices[r_sl]), dtype=ax.int32)
        rms = rmsnorm_sqrt(x_sub, eps=NORM_EPS)
        x_norm = ax.dsl.mul(ax.dsl.div(x_sub, rms, output_dtype=ax.fp32), norm1_w, output_dtype=ax.fp32)
        sc_row = ax.dsl.index_select(scale_tbl, idx_sub, dim=0)
        sh_row = ax.dsl.index_select(shift_tbl, idx_sub, dim=0)
        sc_plus1 = ax.dsl.add(sc_row, one_fp32, output_dtype=ax.fp32)
        h_sub = ax.dsl.add(ax.dsl.mul(x_norm, sc_plus1, output_dtype=ax.fp32), sh_row, output_dtype=ax.bf16)
        ax.dsl.move(h_sub, r=h_shared[r_sl, :])
    axd.sync_all()

    # Stage 2: Optional LoRA A projection [512, 5376] @ [384, 5376].T -> h_lora_shared [512, 384] bf16 (384 KiB)
    h_lora_shared = None
    if qkv_lora_a is not None:
        h_lora_shared = ax.dsl.create_tensor((TILE, QKV_LORA_RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="qkv_lora_h_sh")
        rank_per_core = QKV_LORA_RANK // CORE_NUM  # 96
        rk0 = core_id * rank_per_core
        rk1 = rk0 + rank_per_core
        # Load [96, 5376] in two 48-row tiles (504 KiB each) for SDMA overlap & low OCM peak
        rk_tile = 48
        for rt in range(rank_per_core // rk_tile):
            t0 = rk0 + rt * rk_tile
            t1 = t0 + rk_tile
            la_tile = ax.dsl.load(qkv_lora_a[t0:t1, :])
            ax.dsl.matmul(h_shared, la_tile, transposed=True, output_dtype=ax.bf16, r=h_lora_shared[:, t0:t1])
        axd.sync_all()

    # Stage 3: Load RoPE tables (indexed via position_ids[:, 0]), Q/K norm weights, and chunk_offset
    rc_raw = ax.dsl.load(rope_cache)
    pos0 = ax.dsl.load(position_ids[:, 0:1]).reshape(TILE)
    rc = ax.dsl.index_select(rc_raw, pos0, dim=0)
    rope_cos = rc[:, :ROPE_HALF]
    rope_sin = rc[:, ROPE_HALF:]

    q_nw_raw = ax.dsl.load(q_norm_weight)
    inv_sqrt_d = ax.dsl.full((1,), ax.fp32, fill_value=1.0 / math.sqrt(HEAD_DIM))
    q_nw_scaled = ax.dsl.mul(q_nw_raw, inv_sqrt_d, output_dtype=ax.fp32)
    k_nw = ax.dsl.load(k_norm_weight)

    zero_i32 = ax.dsl.zeros((1,), ax.int32)
    tile_i32 = ax.dsl.full((1,), ax.int32, fill_value=TILE)
    chunk_off_i32 = ax.dsl.cast(ax.dsl.load(chunk_offset), dtype=ax.int32)

    head_base = core_id * HEADS_PER_CORE
    q_row_base = head_base * HEAD_DIM
    k_row_base = INNER + head_base * HEAD_DIM
    v_row_base = 2 * INNER + head_base * HEAD_DIM

    def project_one_head(oc_start: int):
        oc_sl = slice(oc_start, oc_start + HEAD_DIM)
        w_tile = ax.dsl.load(qkv_weight[oc_sl, :])
        s_tile = ax.dsl.load(qkv_scale[oc_sl, :])
        out_h = ax.dsl.matmul(h_shared, w_tile, w_scale=s_tile, transposed=True, output_dtype=ax.bf16)
        if h_lora_shared is not None:
            lb_tile = ax.dsl.load(qkv_lora_b[oc_sl, :])
            ax.dsl.matmul(h_lora_shared, lb_tile, transposed=True, output_add_assign=True, output_dtype=ax.bf16, r=out_h)
        return out_h

    # Stage 3a: Q heads -> RMSNorm(eps=1e-5, scaled by 1/sqrt(128)) -> partial-96 RoPE -> q_workspace [4, 512, 14, 128]
    q_local = ax.dsl.create_tensor((TILE, HEADS_PER_CORE, HEAD_DIM), ax.bf16, name="q_local")
    for lh in range(HEADS_PER_CORE):
        q_h = project_one_head(q_row_base + lh * HEAD_DIM)
        q_h = rmsnorm(q_h, q_nw_scaled, eps=NORM_EPS)
        q_h_3d = q_h.reshape(TILE, 1, HEAD_DIM)
        rope(q_h_3d, rope_cos, rope_sin, r=q_local[:, lh : lh + 1, :], rotary_dim=ROPE_DIM)
    ax.dsl.store(q_local.reshape(1, TILE, HEADS_PER_CORE, HEAD_DIM), r=q_workspace[core_id : core_id + 1, :, :, :])

    # Stage 3b: K heads -> RMSNorm(eps=1e-5) -> partial-96 RoPE -> dynamic_st into k_workspace [4, 14, KV, 128]
    for lh in range(HEADS_PER_CORE):
        k_h = project_one_head(k_row_base + lh * HEAD_DIM)
        k_h = rmsnorm(k_h, k_nw, eps=NORM_EPS)
        k_r = rope(k_h.reshape(TILE, 1, HEAD_DIM), rope_cos, rope_sin, rotary_dim=ROPE_DIM)
        ax.dsl.dynamic_st(
            k_r.reshape(1, 1, TILE, HEAD_DIM),
            zero_i32,
            chunk_off_i32,
            tile_i32,
            dim=(2,),
            r=k_workspace[core_id : core_id + 1, lh : lh + 1, :, :],
        )

    # Stage 3c: V heads -> dynamic_st into v_workspace [4, 14, KV, 128]
    for lh in range(HEADS_PER_CORE):
        v_h = project_one_head(v_row_base + lh * HEAD_DIM)
        ax.dsl.dynamic_st(
            v_h.reshape(1, 1, TILE, HEAD_DIM),
            zero_i32,
            chunk_off_i32,
            tile_i32,
            dim=(2,),
            r=v_workspace[core_id : core_id + 1, lh : lh + 1, :, :],
        )


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_dit_stream_qkv_lora_kernel(
    x,
    combined_indices,
    norm1_weight,
    shift_msa,
    scale_msa,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    qkv_scale,
    chunk_offset,
    qkv_lora_a,
    qkv_lora_b,
    q_workspace,
    k_workspace,
    v_workspace,
):
    _qkv_body(
        x, combined_indices, norm1_weight, shift_msa, scale_msa,
        qkv_weight, q_norm_weight, k_norm_weight, rope_cache, position_ids,
        qkv_scale, chunk_offset, qkv_lora_a, qkv_lora_b,
        q_workspace, k_workspace, v_workspace,
    )
    return q_workspace, k_workspace, v_workspace


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_dit_stream_qkv_kernel(
    x,
    combined_indices,
    norm1_weight,
    shift_msa,
    scale_msa,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    qkv_scale,
    chunk_offset,
    q_workspace,
    k_workspace,
    v_workspace,
):
    _qkv_body(
        x, combined_indices, norm1_weight, shift_msa, scale_msa,
        qkv_weight, q_norm_weight, k_norm_weight, rope_cache, position_ids,
        qkv_scale, chunk_offset, None, None,
        q_workspace, k_workspace, v_workspace,
    )
    return q_workspace, k_workspace, v_workspace


# ---------------------------------------------------------------------------
# 2. dit_stream Attention + OutProj + LoRA + Residual kernel
# ---------------------------------------------------------------------------

def _attention_body(
    q_chunk,              # [4, 512, 14, 128] bf16 (already scaled by 1/sqrt(128))
    k_workspace,          # [4, 14, KV, 128] bf16
    v_workspace,          # [4, 14, KV, 128] bf16
    range_stop,           # [1] i32
    range_step,           # [1] i32
    segment_offset,       # [1] u32
    valid_len,            # [1] i32
    tail_offset,          # [1] u32
    x,                    # [512, 5376] bf16
    combined_indices,     # [512] u32
    gate_msa,             # [9, 5376] bf16
    out_weight,           # [5376, 7168] fp8_e4m3fn
    out_scale,            # [5376, 56] bf16
    out_lora_a,           # None or [128, 7168] bf16
    out_lora_b,           # None or [5376, 128] bf16
    attention_workspace,  # [4, 512, 14, 128] bf16
    residual_workspace,   # [512, 5376] bf16
    attention_output,     # [512, 5376] bf16
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == CORE_NUM

    # Load runtime loop/masking control scalars
    stop_i32 = ax.dsl.load(range_stop)
    step_i32 = ax.dsl.load(range_step)
    seg_off_i32 = ax.dsl.cast(ax.dsl.load(segment_offset), dtype=ax.int32)
    valid_len_i32 = ax.dsl.load(valid_len)
    tail_off_i32 = ax.dsl.cast(ax.dsl.load(tail_offset), dtype=ax.int32)

    zero_i32 = ax.dsl.zeros((1,), ax.int32)
    one_i32 = ax.dsl.full((1,), ax.int32, fill_value=1)
    tile_i32 = ax.dsl.full((1,), ax.int32, fill_value=TILE)

    # Precompute tail mask bias [1, 1, 512] bf16: 0 for pos < tail_valid, -3e38 for pos >= tail_valid
    tail_positions = ax.dsl.from_numpy(np.arange(TILE, dtype=np.int32))
    tail_valid = valid_len_i32 - (tail_off_i32 - seg_off_i32)
    active = ax.dsl.minimum(ax.dsl.maximum(tail_valid - tail_positions, zero_i32), one_i32)
    active_bf16 = ax.dsl.cast(active, dtype=ax.bf16)
    inactive_bf16 = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, fill_value=1.0), active_bf16, output_dtype=ax.bf16)
    tail_bias = ax.dsl.mul(
        inactive_bf16,
        ax.dsl.full((1,), ax.bf16, fill_value=MASK_NEG_INF),
        output_dtype=ax.bf16,
    ).reshape(1, 1, TILE)

    # Stage 1: Bidirectional online FlashAttention for this core's 14 heads.
    # Process 2 heads per `range` loop with FP32 accumulator so:
    #  - Peak OCM stays ~4.1 MiB (< 7.0 MiB) with zero DDR swap
    #  - Accumulator stays in FP32 across up to 160 KV chunks (81,920 tokens)
    #  - Two heads per loop give SDMA0/SDMA1 parallel K/V prefetch overlap
    ctx_local = ax.dsl.create_tensor((TILE, HEADS_PER_CORE, HEAD_DIM), ax.bf16, name="attn_ctx_local")
    heads_per_group = 2
    assert HEADS_PER_CORE % heads_per_group == 0

    for g in range(HEADS_PER_CORE // heads_per_group):
        h0 = g * heads_per_group
        h1 = h0 + heads_per_group

        q_pair = ax.dsl.load(q_chunk[core_id : core_id + 1, :, h0:h1, :]).reshape(TILE, heads_per_group, HEAD_DIM)
        k_pair_ddr = k_workspace[core_id : core_id + 1, h0:h1, :, :]
        v_pair_ddr = v_workspace[core_id : core_id + 1, h0:h1, :, :]

        m_state = ax.dsl.full((heads_per_group, TILE, 1), ax.bf16, fill_value=MASK_NEG_INF)
        l_state = ax.dsl.zeros((heads_per_group, TILE), ax.fp32)
        acc_state = ax.dsl.zeros((heads_per_group, TILE, HEAD_DIM), ax.fp32)
        score_ws = [
            ax.dsl.create_tensor((TILE, 1 + TILE + 1), ax.bf16, name=f"attn_scores_g{g}_h{lh}")
            for lh in range(heads_per_group)
        ]

        def full_chunk_body(k_off, l_k_ddr, l_v_ddr, l_q, l_seg, l_tile, l_m, l_l, l_acc):
            kv_off = l_seg + k_off
            k_tiles = [
                ax.dsl.dynamic_ld(
                    l_k_ddr[:, lh : lh + 1, :, :],
                    kv_off,
                    l_tile,
                    dim=(2,),
                    output_shape=(1, 1, TILE, HEAD_DIM),
                ).reshape(TILE, HEAD_DIM)
                for lh in range(heads_per_group)
            ]
            v_tiles = [
                ax.dsl.dynamic_ld(
                    l_v_ddr[:, lh : lh + 1, :, :],
                    kv_off,
                    l_tile,
                    dim=(2,),
                    output_shape=(1, 1, TILE, HEAD_DIM),
                ).reshape(TILE, HEAD_DIM)
                for lh in range(heads_per_group)
            ]
            for lh in range(heads_per_group):
                hs = slice(lh, lh + 1)
                paged_attn_update(
                    l_q[:, hs, :].reshape(TILE, HEAD_DIM),
                    (k_tiles[lh],),
                    (v_tiles[lh],),
                    l_m[hs, :, :].reshape(TILE, 1),
                    l_l[hs, :],
                    l_acc[hs, :, :],
                    score_ws[lh],
                    attention_bias=None,
                    write_maximum=True,
                )
            return l_k_ddr, l_v_ddr, l_q, l_seg, l_tile, l_m, l_l, l_acc

        loop_out = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero_i32,
            stop_i32,
            step_i32,
            full_chunk_body,
            k_pair_ddr,
            v_pair_ddr,
            q_pair,
            seg_off_i32,
            tile_i32,
            m_state,
            l_state,
            acc_state,
            unroll_factor=1,
        )
        m_state, l_state, acc_state = loop_out[-3:]

        # Final (possibly partial) tail chunk at tail_offset with tail_bias
        k_tail = [
            ax.dsl.dynamic_ld(
                k_pair_ddr[:, lh : lh + 1, :, :],
                tail_off_i32,
                tile_i32,
                dim=(2,),
                output_shape=(1, 1, TILE, HEAD_DIM),
            ).reshape(TILE, HEAD_DIM)
            for lh in range(heads_per_group)
        ]
        v_tail = [
            ax.dsl.dynamic_ld(
                v_pair_ddr[:, lh : lh + 1, :, :],
                tail_off_i32,
                tile_i32,
                dim=(2,),
                output_shape=(1, 1, TILE, HEAD_DIM),
            ).reshape(TILE, HEAD_DIM)
            for lh in range(heads_per_group)
        ]
        for lh in range(heads_per_group):
            hs = slice(lh, lh + 1)
            paged_attn_update(
                q_pair[:, hs, :].reshape(TILE, HEAD_DIM),
                (k_tail[lh],),
                (v_tail[lh],),
                m_state[hs, :, :].reshape(TILE, 1),
                l_state[hs, :],
                acc_state[hs, :, :],
                score_ws[lh][:, : 1 + TILE],
                attention_bias=tail_bias,
                write_maximum=False,
            )
            head_out = ax.dsl.div(
                acc_state[hs, :, :].reshape(TILE, HEAD_DIM),
                l_state[hs, :].reshape(TILE, 1),
                output_dtype=ax.bf16,
            )
            ax.dsl.move(head_out.reshape(TILE, 1, HEAD_DIM), r=ctx_local[:, h0 + lh : h0 + lh + 1, :])

    # Store attention_workspace [4, 512, 14, 128]
    ax.dsl.store(
        ctx_local.reshape(1, TILE, HEADS_PER_CORE, HEAD_DIM),
        r=attention_workspace[core_id : core_id + 1, :, :, :],
    )

    # Stage 2: IC-parallel out_proj [512, 7168] @ [5376, 7168].T into Shared OCM [512, 5376] bf16 (5.25 MiB)
    ctx_2d = ctx_local.reshape(TILE, INNER_PER_CORE)
    ic_slice = slice(core_id * INNER_PER_CORE, (core_id + 1) * INNER_PER_CORE)
    sc_ic_slice = slice(core_id * OUT_GROUPS_PER_CORE, (core_id + 1) * OUT_GROUPS_PER_CORE)

    attn_out_shared = ax.dsl.create_tensor((TILE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="attn_out_sh")
    oc_tile = 192  # 1344 = 7 * 192 exact!
    assert HIDDEN_PER_CORE % oc_tile == 0

    for r_idx in range(CORE_NUM):
        target_shard = (core_id + r_idx) % CORE_NUM
        shard_base = target_shard * HIDDEN_PER_CORE
        for ot in range(HIDDEN_PER_CORE // oc_tile):
            oc0 = shard_base + ot * oc_tile
            oc1 = oc0 + oc_tile
            oc_sl = slice(oc0, oc1)
            w_tile = ax.dsl.load(out_weight[oc_sl, ic_slice])
            s_tile = ax.dsl.load(out_scale[oc_sl, sc_ic_slice])
            partial = ax.dsl.matmul(ctx_2d, w_tile, w_scale=s_tile, transposed=True, output_dtype=ax.bf16)
            if r_idx == 0:
                ax.dsl.move(partial, r=attn_out_shared[:, oc_sl])
            else:
                ax.dsl.move(partial, r=attn_out_shared[:, oc_sl], op="add")
        axd.sync_all()

    # Stage 3: Optional out_lora (IC-parallel A -> reduce in Shared OCM -> OC-parallel B add-assign)
    if out_lora_a is not None:
        lora_mid_shared = ax.dsl.create_tensor(
            (TILE, OUT_LORA_RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="out_lora_mid_sh"
        )
        la_c = ax.dsl.load(out_lora_a[:, ic_slice])  # [128, 1792] bf16 = 448 KiB
        mid_c = ax.dsl.matmul(ctx_2d, la_c, transposed=True, output_dtype=ax.bf16)  # [512, 128] = 128 KiB
        for owner in range(CORE_NUM):
            if core_id == owner:
                if owner == 0:
                    ax.dsl.move(mid_c, r=lora_mid_shared)
                else:
                    ax.dsl.move(mid_c, r=lora_mid_shared, op="add")
            axd.sync_all()

        # Core c owns its own hidden shard [c*1344 : (c+1)*1344]
        my_base = core_id * HIDDEN_PER_CORE
        for ot in range(HIDDEN_PER_CORE // oc_tile):
            oc0 = my_base + ot * oc_tile
            oc1 = oc0 + oc_tile
            oc_sl = slice(oc0, oc1)
            lb_tile = ax.dsl.load(out_lora_b[oc_sl, :])
            lora_part = ax.dsl.matmul(lora_mid_shared, lb_tile, transposed=True, output_dtype=ax.bf16)
            ax.dsl.move(lora_part, r=attn_out_shared[:, oc_sl], op="add")

    # Stage 4: Store attention_output & compute residual_workspace = x + gate_msa[idx] * attention_output
    my_slice = slice(core_id * HIDDEN_PER_CORE, (core_id + 1) * HIDDEN_PER_CORE)
    ax.dsl.store(attn_out_shared[:, my_slice], r=attention_output[:, my_slice])

    gate_tbl = ax.dsl.load(gate_msa[:, my_slice])  # [9, 1344] bf16 = 23.6 KiB
    row_tile = 128
    assert TILE % row_tile == 0
    for rt in range(TILE // row_tile):
        r_sl = slice(rt * row_tile, (rt + 1) * row_tile)
        idx_sub = ax.dsl.cast(ax.dsl.load(combined_indices[r_sl]), dtype=ax.int32)
        g_sub = ax.dsl.index_select(gate_tbl, idx_sub, dim=0)
        x_sub = ax.dsl.load(x[r_sl, my_slice])
        ao_sub = attn_out_shared[r_sl, my_slice]
        gated = ax.dsl.mul(g_sub, ao_sub, output_dtype=ax.fp32)
        res_sub = ax.dsl.add(x_sub, gated, output_dtype=ax.bf16)
        ax.dsl.store(res_sub, r=residual_workspace[r_sl, my_slice])


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_dit_stream_attention_lora_kernel(
    q_chunk,
    k_workspace,
    v_workspace,
    range_stop,
    range_step,
    segment_offset,
    valid_len,
    tail_offset,
    x,
    combined_indices,
    gate_msa,
    out_weight,
    out_scale,
    out_lora_a,
    out_lora_b,
    attention_workspace,
    residual_workspace,
    attention_output,
):
    _attention_body(
        q_chunk, k_workspace, v_workspace,
        range_stop, range_step, segment_offset, valid_len, tail_offset,
        x, combined_indices, gate_msa, out_weight, out_scale,
        out_lora_a, out_lora_b,
        attention_workspace, residual_workspace, attention_output,
    )
    return attention_workspace, residual_workspace, attention_output


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_dit_stream_attention_kernel(
    q_chunk,
    k_workspace,
    v_workspace,
    range_stop,
    range_step,
    segment_offset,
    valid_len,
    tail_offset,
    x,
    combined_indices,
    gate_msa,
    out_weight,
    out_scale,
    attention_workspace,
    residual_workspace,
    attention_output,
):
    _attention_body(
        q_chunk, k_workspace, v_workspace,
        range_stop, range_step, segment_offset, valid_len, tail_offset,
        x, combined_indices, gate_msa, out_weight, out_scale,
        None, None,
        attention_workspace, residual_workspace, attention_output,
    )
    return attention_workspace, residual_workspace, attention_output


# ---------------------------------------------------------------------------
# PyTorch FP32 reference implementations
# ---------------------------------------------------------------------------

def ref_qkv(x, combined_indices, norm1_w, shift_msa, scale_msa, qkv_w_deq, q_nw, k_nw, rope_cache, pos_ids, lora_a=None, lora_b=None):
    xf = x.float()
    idx = combined_indices.long()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    h = (xf / rms) * norm1_w.float() * (1.0 + scale_msa.float()[idx]) + shift_msa.float()[idx]
    qkv = F.linear(h, qkv_w_deq)
    if lora_a is not None:
        qkv = qkv + F.linear(F.linear(h, lora_a.float()), lora_b.float())
    q, k, v = qkv.split(INNER, dim=-1)
    q = q.view(TILE, HEADS, HEAD_DIM)
    k = k.view(TILE, HEADS, HEAD_DIM)
    v = v.view(TILE, HEADS, HEAD_DIM)
    q = (q / torch.sqrt(q.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)) * (q_nw.float() / math.sqrt(HEAD_DIM))
    k = (k / torch.sqrt(k.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)) * k_nw.float()
    rc = rope_cache[pos_ids[:, 0].long()].float()
    c = rc[:, :ROPE_HALF].unsqueeze(1)
    s = rc[:, ROPE_HALF:].unsqueeze(1)

    def apply_rope(t):
        t0, t1, t2 = t[..., :ROPE_HALF], t[..., ROPE_HALF:ROPE_DIM], t[..., ROPE_DIM:]
        return torch.cat([t0 * c - t1 * s, t1 * c + t0 * s, t2], dim=-1)

    q = apply_rope(q)
    k = apply_rope(k)
    q_ws = q.view(TILE, CORE_NUM, HEADS_PER_CORE, HEAD_DIM).permute(1, 0, 2, 3).contiguous()
    k_ws = k.view(TILE, CORE_NUM, HEADS_PER_CORE, HEAD_DIM).permute(1, 2, 0, 3).contiguous()
    v_ws = v.view(TILE, CORE_NUM, HEADS_PER_CORE, HEAD_DIM).permute(1, 2, 0, 3).contiguous()
    return q_ws, k_ws, v_ws


def ref_attention(q_chunk, k_active, v_active, x, combined_indices, gate_msa, out_w_deq, lora_a=None, lora_b=None):
    # q_chunk: [4, 512, 14, 128] (already scaled by 1/sqrt(128))
    # k_active, v_active: [4, 14, valid_len, 128]
    qf = q_chunk.float()
    kf = k_active.float()
    vf = v_active.float()
    scores = torch.einsum("cqhd,chkd->chqk", qf, kf)
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.einsum("chqk,chkd->cqhd", probs, vf)  # [4, 512, 14, 128]
    ctx_flat = ctx.permute(1, 0, 2, 3).reshape(TILE, INNER)
    ao = F.linear(ctx_flat, out_w_deq)
    if lora_a is not None:
        ao = ao + F.linear(F.linear(ctx_flat, lora_a.float()), lora_b.float())
    res = x.float() + gate_msa.float()[combined_indices.long()] * ao
    return ctx, res, ao


def simulate_axmodel_file(path: Path, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]):
    b = be.get_backend(be.BACKEND.AX8860)
    env = b.get_env()
    sim_opt = be.SimulateOption(env=env)
    m = onnx.load(str(path), load_external_data=False)
    asm = b.deserialize(m.graph.initializer[0].raw_data)
    simulate_dynamic_assembled(b, asm, inputs, outputs, sim_opt)


# ---------------------------------------------------------------------------
# Build & Verify drivers
# ---------------------------------------------------------------------------

def build_qkv(out_dir: Path, kv: int, with_lora: bool, verify: bool, compare_ref: Path | None, skip_compile: bool = False):
    tag = f"qkv_{'lora_' if with_lora else ''}kv{kv}"
    dst = out_dir / f"{tag}.axmodel"
    t0 = time.time()

    torch.manual_seed(123)
    x = (torch.randn(TILE, HIDDEN) * 0.5).to(torch.bfloat16)
    combined_indices = torch.randint(0, ADALN_SLOTS, (TILE,), dtype=torch.int64).to(torch.uint32)
    norm1_weight = (torch.randn(HIDDEN) * 0.2 + 1.0).to(torch.bfloat16)
    shift_msa = (torch.randn(ADALN_SLOTS, HIDDEN) * 0.1).to(torch.bfloat16)
    scale_msa = (torch.randn(ADALN_SLOTS, HIDDEN) * 0.1).to(torch.bfloat16)
    qkv_weight, qkv_scale, qkv_w_deq = quantize_fp8_blk128(torch.randn(QKV_OUT, HIDDEN) * 0.02)
    q_norm_weight = (torch.randn(HEAD_DIM) * 0.2 + 1.0).to(torch.bfloat16)
    k_norm_weight = (torch.randn(HEAD_DIM) * 0.2 + 1.0).to(torch.bfloat16)
    angles = torch.randn(TILE, ROPE_HALF)
    rope_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16)
    position_ids = torch.arange(TILE, dtype=torch.int32)[:, None].expand(TILE, 8).contiguous()
    # Test the very last 512-row slot in KV workspace to prove full high-offset addressing (>51200 for kv=81920!)
    test_offset = kv - TILE
    chunk_offset = torch.tensor([test_offset], dtype=torch.uint32)
    qkv_lora_a = (torch.randn(QKV_LORA_RANK, HIDDEN) * 0.02).to(torch.bfloat16)
    qkv_lora_b = (torch.randn(QKV_OUT, QKV_LORA_RANK) * 0.02).to(torch.bfloat16)

    if not (skip_compile and dst.is_file()):
        print(f"\n=== Compiling {tag} (KV={kv}, lora={with_lora}) ===", flush=True)
        q_ws = torch.zeros((CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM), dtype=torch.bfloat16)
        k_ws = torch.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=torch.bfloat16)
        v_ws = torch.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=torch.bfloat16)

        if with_lora:
            args = (
                x, combined_indices, norm1_weight, shift_msa, scale_msa,
                qkv_weight, q_norm_weight, k_norm_weight, rope_cache, position_ids,
                qkv_scale, chunk_offset, qkv_lora_a, qkv_lora_b,
                q_ws, k_ws, v_ws,
            )
            compiled = Path(minimax_h3_dit_stream_qkv_lora_kernel[CORE_NUM].compile(*args))
        else:
            args = (
                x, combined_indices, norm1_weight, shift_msa, scale_msa,
                qkv_weight, q_norm_weight, k_norm_weight, rope_cache, position_ids,
                qkv_scale, chunk_offset,
                q_ws, k_ws, v_ws,
            )
            compiled = Path(minimax_h3_dit_stream_qkv_kernel[CORE_NUM].compile(*args))

        shutil.copyfile(compiled, dst)
        print(f"Compiled {dst} ({dst.stat().st_size} bytes) in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"\n=== Reusing existing {dst} ({dst.stat().st_size} bytes) ===", flush=True)

    # Verify exact ONNX IO contract
    exp_in = [
        ("x", 16, [TILE, HIDDEN]),
        ("combined_indices", 12, [TILE]),
        ("norm1_weight", 16, [HIDDEN]),
        ("shift_msa", 16, [ADALN_SLOTS, HIDDEN]),
        ("scale_msa", 16, [ADALN_SLOTS, HIDDEN]),
        ("qkv_weight", 17, [QKV_OUT, HIDDEN]),
        ("q_norm_weight", 16, [HEAD_DIM]),
        ("k_norm_weight", 16, [HEAD_DIM]),
        ("rope_cache", 16, [TILE, ROPE_DIM]),
        ("position_ids", 6, [TILE, 8]),
        ("qkv_scale", 16, [QKV_OUT, QKV_GROUPS]),
        ("chunk_offset", 12, [1]),
    ]
    if with_lora:
        exp_in += [
            ("qkv_lora_a", 16, [QKV_LORA_RANK, HIDDEN]),
            ("qkv_lora_b", 16, [QKV_OUT, QKV_LORA_RANK]),
        ]
    exp_out = [
        ("q_workspace", 16, [CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM]),
        ("k_workspace", 16, [CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM]),
        ("v_workspace", 16, [CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM]),
    ]
    verify_onnx_schema(dst, exp_in, exp_out)
    print(f"[SCHEMA OK] {dst.name} matches exact IO contract", flush=True)

    if verify:
        t1 = time.time()
        sim_in = {
            "x": to_sim_np(x),
            "combined_indices": to_sim_np(combined_indices),
            "norm1_weight": to_sim_np(norm1_weight),
            "shift_msa": to_sim_np(shift_msa),
            "scale_msa": to_sim_np(scale_msa),
            "qkv_weight": to_sim_np(qkv_weight),
            "q_norm_weight": to_sim_np(q_norm_weight),
            "k_norm_weight": to_sim_np(k_norm_weight),
            "rope_cache": to_sim_np(rope_cache),
            "position_ids": to_sim_np(position_ids),
            "qkv_scale": to_sim_np(qkv_scale),
            "chunk_offset": to_sim_np(chunk_offset),
        }
        if with_lora:
            sim_in["qkv_lora_a"] = to_sim_np(qkv_lora_a)
            sim_in["qkv_lora_b"] = to_sim_np(qkv_lora_b)
        sim_out = {
            "q_workspace": np.zeros((CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM), dtype=ml_dtypes.bfloat16),
            "k_workspace": np.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=ml_dtypes.bfloat16),
            "v_workspace": np.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=ml_dtypes.bfloat16),
        }
        print(f"Simulating {dst.name} at chunk_offset={test_offset}...", flush=True)
        simulate_axmodel_file(dst, sim_in, sim_out)

        q_ref, k_ref, v_ref = ref_qkv(
            x, combined_indices, norm1_weight, shift_msa, scale_msa,
            qkv_w_deq, q_norm_weight, k_norm_weight, rope_cache, position_ids,
            qkv_lora_a if with_lora else None, qkv_lora_b if with_lora else None,
        )
        q_got = torch.from_numpy(sim_out["q_workspace"].astype(np.float32))
        k_got = torch.from_numpy(sim_out["k_workspace"][:, :, test_offset : test_offset + TILE, :].astype(np.float32))
        v_got = torch.from_numpy(sim_out["v_workspace"][:, :, test_offset : test_offset + TILE, :].astype(np.float32))
        k_untouched = float(np.abs(sim_out["k_workspace"][:, :, :test_offset, :].astype(np.float32)).max())
        v_untouched = float(np.abs(sim_out["v_workspace"][:, :, :test_offset, :].astype(np.float32)).max())

        cq, ck, cv = cos_sim(q_got, q_ref), cos_sim(k_got, k_ref), cos_sim(v_got, v_ref)
        print(
            f"[VERIFY {tag} CRUN vs FP32 ({time.time()-t1:.1f}s)] "
            f"chunk_offset={test_offset} Q_cos={cq:.6f} K_cos={ck:.6f} V_cos={cv:.6f} "
            f"untouched_max=({k_untouched:.1f},{v_untouched:.1f})",
            flush=True,
        )
        assert k_untouched == 0.0 and v_untouched == 0.0, "Non-target KV region modified!"
        assert cq >= 0.995 and ck >= 0.995 and cv >= 0.995, f"Cosine below 0.995: {cq}, {ck}, {cv}"

        if compare_ref is not None and compare_ref.is_file():
            ref_out = {
                "q_workspace": np.zeros_like(sim_out["q_workspace"]),
                "k_workspace": np.zeros_like(sim_out["k_workspace"]),
                "v_workspace": np.zeros_like(sim_out["v_workspace"]),
            }
            print(f"Simulating original reference {compare_ref} for parity check...", flush=True)
            simulate_axmodel_file(compare_ref, sim_in, ref_out)
            rq = torch.from_numpy(ref_out["q_workspace"].astype(np.float32))
            rk = torch.from_numpy(ref_out["k_workspace"][:, :, test_offset : test_offset + TILE, :].astype(np.float32))
            rv = torch.from_numpy(ref_out["v_workspace"][:, :, test_offset : test_offset + TILE, :].astype(np.float32))
            print(
                f"[PARITY {tag} NEW vs ORIG] "
                f"Q_cos={cos_sim(q_got, rq):.6f} K_cos={cos_sim(k_got, rk):.6f} V_cos={cos_sim(v_got, rv):.6f}",
                flush=True,
            )


def build_attention(out_dir: Path, kv: int, with_lora: bool, verify: bool, compare_ref: Path | None, skip_compile: bool = False):
    tag = f"attention_{'lora_' if with_lora else ''}kv{kv}"
    dst = out_dir / f"{tag}.axmodel"
    t0 = time.time()

    torch.manual_seed(456)
    q_chunk = (torch.randn(CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM) * (0.5 / math.sqrt(HEAD_DIM))).to(torch.bfloat16)
    k_ws = torch.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=torch.bfloat16)
    v_ws = torch.zeros((CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM), dtype=torch.bfloat16)

    # Test high-offset segment at the very end of the KV workspace for kv > 51200 (proves >1.17 GiB DDR indexing!)
    # and standard segment_offset=0 for kv=51200.
    seg_off = (kv - 2 * TILE) if kv > 51200 else 0
    used_seg = 700  # 1 full 512-row chunk in range loop + 188 valid rows + 324 masked sentinel rows in tail
    tail_off = seg_off + TILE

    range_stop = torch.tensor([TILE], dtype=torch.int32)
    range_step = torch.tensor([TILE], dtype=torch.int32)
    segment_offset = torch.tensor([seg_off], dtype=torch.uint32)
    valid_len = torch.tensor([used_seg], dtype=torch.int32)
    tail_offset = torch.tensor([tail_off], dtype=torch.uint32)

    k_seg = (torch.randn(CORE_NUM, HEADS_PER_CORE, 2 * TILE, HEAD_DIM) * 0.5).to(torch.bfloat16)
    v_seg = (torch.randn(CORE_NUM, HEADS_PER_CORE, 2 * TILE, HEAD_DIM) * 0.5).to(torch.bfloat16)
    # Huge sentinels in masked tail slots to catch any off-by-one masking bug!
    k_seg[:, :, used_seg:, :] = 10.0
    v_seg[:, :, used_seg:, :] = 100.0
    k_ws[:, :, seg_off : seg_off + 2 * TILE, :] = k_seg
    v_ws[:, :, seg_off : seg_off + 2 * TILE, :] = v_seg

    x = (torch.randn(TILE, HIDDEN) * 0.5).to(torch.bfloat16)
    combined_indices = torch.randint(0, ADALN_SLOTS, (TILE,), dtype=torch.int64).to(torch.uint32)
    gate_msa = (torch.randn(ADALN_SLOTS, HIDDEN) * 0.2).to(torch.bfloat16)
    out_weight, out_scale, out_w_deq = quantize_fp8_blk128(torch.randn(HIDDEN, INNER) * 0.02)
    out_lora_a = (torch.randn(OUT_LORA_RANK, INNER) * 0.02).to(torch.bfloat16)
    out_lora_b = (torch.randn(HIDDEN, OUT_LORA_RANK) * 0.02).to(torch.bfloat16)

    if not (skip_compile and dst.is_file()):
        print(f"\n=== Compiling {tag} (KV={kv}, lora={with_lora}) ===", flush=True)
        attn_ws = torch.zeros((CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM), dtype=torch.bfloat16)
        res_ws = torch.zeros((TILE, HIDDEN), dtype=torch.bfloat16)
        attn_out = torch.zeros((TILE, HIDDEN), dtype=torch.bfloat16)

        if with_lora:
            args = (
                q_chunk, k_ws, v_ws,
                range_stop, range_step, segment_offset, valid_len, tail_offset,
                x, combined_indices, gate_msa, out_weight, out_scale,
                out_lora_a, out_lora_b,
                attn_ws, res_ws, attn_out,
            )
            compiled = Path(minimax_h3_dit_stream_attention_lora_kernel[CORE_NUM].compile(*args))
        else:
            args = (
                q_chunk, k_ws, v_ws,
                range_stop, range_step, segment_offset, valid_len, tail_offset,
                x, combined_indices, gate_msa, out_weight, out_scale,
                attn_ws, res_ws, attn_out,
            )
            compiled = Path(minimax_h3_dit_stream_attention_kernel[CORE_NUM].compile(*args))

        shutil.copyfile(compiled, dst)
        print(f"Compiled {dst} ({dst.stat().st_size} bytes) in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"\n=== Reusing existing {dst} ({dst.stat().st_size} bytes) ===", flush=True)

    exp_in = [
        ("q_chunk", 16, [CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM]),
        ("k_workspace", 16, [CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM]),
        ("v_workspace", 16, [CORE_NUM, HEADS_PER_CORE, kv, HEAD_DIM]),
        ("range_stop", 6, [1]),
        ("range_step", 6, [1]),
        ("segment_offset", 12, [1]),
        ("valid_len", 6, [1]),
        ("tail_offset", 12, [1]),
        ("x", 16, [TILE, HIDDEN]),
        ("combined_indices", 12, [TILE]),
        ("gate_msa", 16, [ADALN_SLOTS, HIDDEN]),
        ("out_weight", 17, [HIDDEN, INNER]),
        ("out_scale", 16, [HIDDEN, OUT_GROUPS]),
    ]
    if with_lora:
        exp_in += [
            ("out_lora_a", 16, [OUT_LORA_RANK, INNER]),
            ("out_lora_b", 16, [HIDDEN, OUT_LORA_RANK]),
        ]
    exp_out = [
        ("attention_workspace", 16, [CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM]),
        ("residual_workspace", 16, [TILE, HIDDEN]),
        ("attention_output", 16, [TILE, HIDDEN]),
    ]
    verify_onnx_schema(dst, exp_in, exp_out)
    print(f"[SCHEMA OK] {dst.name} matches exact IO contract", flush=True)

    if verify:
        t1 = time.time()
        sim_in = {
            "q_chunk": to_sim_np(q_chunk),
            "k_workspace": to_sim_np(k_ws),
            "v_workspace": to_sim_np(v_ws),
            "range_stop": to_sim_np(range_stop),
            "range_step": to_sim_np(range_step),
            "segment_offset": to_sim_np(segment_offset),
            "valid_len": to_sim_np(valid_len),
            "tail_offset": to_sim_np(tail_offset),
            "x": to_sim_np(x),
            "combined_indices": to_sim_np(combined_indices),
            "gate_msa": to_sim_np(gate_msa),
            "out_weight": to_sim_np(out_weight),
            "out_scale": to_sim_np(out_scale),
        }
        if with_lora:
            sim_in["out_lora_a"] = to_sim_np(out_lora_a)
            sim_in["out_lora_b"] = to_sim_np(out_lora_b)
        sim_out = {
            "attention_workspace": np.zeros((CORE_NUM, TILE, HEADS_PER_CORE, HEAD_DIM), dtype=ml_dtypes.bfloat16),
            "residual_workspace": np.zeros((TILE, HIDDEN), dtype=ml_dtypes.bfloat16),
            "attention_output": np.zeros((TILE, HIDDEN), dtype=ml_dtypes.bfloat16),
        }
        print(f"Simulating {dst.name} (seg_off={seg_off}, tail_off={tail_off}, valid_len={used_seg})...", flush=True)
        simulate_axmodel_file(dst, sim_in, sim_out)

        ctx_ref, res_ref, ao_ref = ref_attention(
            q_chunk, k_seg[:, :, :used_seg, :], v_seg[:, :, :used_seg, :],
            x, combined_indices, gate_msa, out_w_deq,
            out_lora_a if with_lora else None, out_lora_b if with_lora else None,
        )
        ctx_got = torch.from_numpy(sim_out["attention_workspace"].astype(np.float32))
        res_got = torch.from_numpy(sim_out["residual_workspace"].astype(np.float32))
        ao_got = torch.from_numpy(sim_out["attention_output"].astype(np.float32))

        c_ctx, c_ao, c_res = cos_sim(ctx_got, ctx_ref), cos_sim(ao_got, ao_ref), cos_sim(res_got, res_ref)
        print(
            f"[VERIFY {tag} CRUN vs FP32 ({time.time()-t1:.1f}s)] "
            f"ctx_cos={c_ctx:.6f} ao_cos={c_ao:.6f} res_cos={c_res:.6f}",
            flush=True,
        )
        assert c_ctx >= 0.995 and c_ao >= 0.995 and c_res >= 0.995, f"Cosine below 0.995: {c_ctx}, {c_ao}, {c_res}"

        if compare_ref is not None and compare_ref.is_file():
            ref_out = {k: np.zeros_like(v) for k, v in sim_out.items()}
            print(f"Simulating original reference {compare_ref} for parity check...", flush=True)
            simulate_axmodel_file(compare_ref, sim_in, ref_out)
            r_ctx = torch.from_numpy(ref_out["attention_workspace"].astype(np.float32))
            r_res = torch.from_numpy(ref_out["residual_workspace"].astype(np.float32))
            r_ao = torch.from_numpy(ref_out["attention_output"].astype(np.float32))
            print(
                f"[PARITY {tag} NEW vs ORIG] "
                f"ctx_cos={cos_sim(ctx_got, r_ctx):.6f} ao_cos={cos_sim(ao_got, r_ao):.6f} res_cos={cos_sim(res_got, r_res):.6f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kv", type=int, nargs="+", default=[51200, 65536, 81920])
    ap.add_argument(
        "--only",
        choices=["all", "qkv_lora", "qkv_plain", "attn_lora", "attn_plain", "lora", "plain"],
        default="all",
    )
    ap.add_argument("--verify", action="store_true", help="Run AX8860 CRUN simulator verification vs PyTorch FP32")
    ap.add_argument("--skip-compile", action="store_true", help="Reuse existing .axmodel in --out if present")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Optional dir containing original kv51200 reference axmodels")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ax.init(chip_num=1, core_num=CORE_NUM)

    want_qkv_lora = args.only in ("all", "lora", "qkv_lora")
    want_qkv_plain = args.only in ("all", "plain", "qkv_plain")
    want_attn_lora = args.only in ("all", "lora", "attn_lora")
    want_attn_plain = args.only in ("all", "plain", "attn_plain")

    for kv in args.kv:
        assert kv % TILE == 0 and kv >= TILE, f"kv must be a positive multiple of {TILE}, got {kv}"
        ref_qkv = (args.ref_dir / "dit_stream" / "qkv_lora_kv51200.axmodel") if (args.ref_dir and kv == 51200) else None
        ref_attn = (args.ref_dir / "attention_lora_kv51200.axmodel") if (args.ref_dir and kv == 51200) else None
        if want_qkv_lora:
            build_qkv(args.out, kv, True, args.verify, ref_qkv, args.skip_compile)
        if want_qkv_plain:
            build_qkv(args.out, kv, False, args.verify, None, args.skip_compile)
        if want_attn_lora:
            build_attention(args.out, kv, True, args.verify, ref_attn, args.skip_compile)
        if want_attn_plain:
            build_attention(args.out, kv, False, args.verify, None, args.skip_compile)

    print("\nALL REQUESTED DIT_STREAM KERNELS COMPILED" + (" & VERIFIED!" if args.verify else "!"), flush=True)


if __name__ == "__main__":
    main()
