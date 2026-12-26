#!/usr/bin/env python3
"""Export MiniMax-H3 Audio VAE Encoder (DAC 1D CNN + Causal AttnProjection + mean_proj + norm)
to ONNX and verify numerically against ComfyUI's MiniMaxH3AudioVAE.encode().

Supports compiling to AX8860 NPU4 .axmodel via `pulsar2 build`:
  Input:  waveform [1, 1, L] float32 (mono 32 kHz waveform in [-1, 1], L = T * 800)
  Output: latent   [1, 32, T] float32 (normalized per-channel posterior mean)

Stereo waveforms [2, L] simply run the kernel twice (left & right channels) and
assemble [32, 2, T] — matching MiniMaxH3AudioVAE.encode() exactly.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", str(Path(__file__).resolve().parents[2] / "ComfyUI")))
if COMFY_ROOT.is_dir() and str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


class ExportableSnake1d(nn.Module):
    def __init__(self, alpha: torch.Tensor):
        super().__init__()
        self.register_buffer("alpha", alpha.float().contiguous())
        self.register_buffer("inv_alpha", (alpha.float() + 1e-9).reciprocal().contiguous())

    def forward(self, x):
        s = torch.sin(x * self.alpha)
        return x + (s * s) * self.inv_alpha


class ExportableAudioEncoder(nn.Module):
    """Exact ONNX-clean replica of MiniMaxH3AudioVAE.encode() for a single mono channel."""

    def __init__(self, sd: dict[str, torch.Tensor], seq_t: int):
        super().__init__()
        self.seq_t = seq_t
        self.hop_length = 800

        # Build exact encoder sequential blocks
        def mk_conv1d(prefix: str, stride: int = 1, dilation: int = 1, padding: int = 0):
            w = sd[prefix + ".weight"].float()
            b = sd[prefix + ".bias"].float()
            c = nn.Conv1d(w.shape[1], w.shape[0], w.shape[2], stride=stride, dilation=dilation, padding=padding)
            c.weight.data.copy_(w)
            c.bias.data.copy_(b)
            return c

        # block.0: Conv1d(1, 64, k=7, pad=3)
        self.conv_in = mk_conv1d("encoder.block.0", padding=3)

        # block.1..5: EncoderBlock(stride in (2,4,4,5,5))
        strides = (2, 4, 4, 5, 5)
        self.stages = nn.ModuleList()
        for si, st in enumerate(strides, start=1):
            res_units = nn.ModuleList()
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"encoder.block.{si}.block.{ri}.block"
                pad = ((7 - 1) * dil) // 2
                res_units.append(nn.ModuleList([
                    ExportableSnake1d(sd[f"{rp}.0.alpha"]),
                    mk_conv1d(f"{rp}.1", dilation=dil, padding=pad),
                    ExportableSnake1d(sd[f"{rp}.2.alpha"]),
                    mk_conv1d(f"{rp}.3", padding=0),
                ]))
            act_down = ExportableSnake1d(sd[f"encoder.block.{si}.block.3.alpha"])
            conv_down = mk_conv1d(f"encoder.block.{si}.block.4", stride=st, padding=math.ceil(st / 2))
            self.stages.append(nn.ModuleDict({
                "res": res_units,
                "act": act_down,
                "down": conv_down,
            }))

        self.final_act = ExportableSnake1d(sd["encoder.block.6.alpha"])
        self.conv_out = mk_conv1d("encoder.block.7", padding=1)

        # pre_block: AttnProjection(in_dim=2048, out_dim=32, num_heads=8, mlp_ratio=2)
        def mk_ln(prefix: str):
            w = sd[prefix + ".weight"].float()
            b = sd[prefix + ".bias"].float()
            ln = nn.LayerNorm(w.shape[0])
            ln.weight.data.copy_(w)
            ln.bias.data.copy_(b)
            return ln

        def mk_lin(prefix: str, custom_bias: torch.Tensor | None = None):
            w = sd[prefix + ".weight"].float()
            b = custom_bias if custom_bias is not None else sd.get(prefix + ".bias")
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
            lin.weight.data.copy_(w)
            if b is not None:
                lin.bias.data.copy_(b.float())
            return lin

        self.norm1 = mk_ln("pre_block.norm1")
        qkv_bias = torch.cat([
            sd["pre_block.attn.q_bias"].float(),
            torch.zeros_like(sd["pre_block.attn.q_bias"].float()),
            sd["pre_block.attn.v_bias"].float(),
        ], dim=0)
        self.qkv = mk_lin("pre_block.attn.qkv", custom_bias=qkv_bias)
        self.attn_proj = mk_lin("pre_block.attn.proj")
        self.norm3 = mk_ln("pre_block.norm3")
        self.skip_proj = mk_lin("pre_block.proj")
        self.norm2 = mk_ln("pre_block.norm2")
        self.mlp_norm = mk_ln("pre_block.mlp.norm")
        self.mlp_w0 = mk_lin("pre_block.mlp.w0")
        self.mlp_w1 = mk_lin("pre_block.mlp.w1")
        self.mlp_w2 = mk_lin("pre_block.mlp.w2")

        # Causal mask [1, 1, T, T]
        mask = torch.triu(torch.full((seq_t, seq_t), -1e4, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_mask", mask.view(1, 1, seq_t, seq_t))

        # mean_proj + normalization
        self.mean_proj = mk_conv1d("mean_proj", padding=0)
        self.register_buffer("latents_mean", sd["latents_mean"].float().view(1, 32, 1))
        self.register_buffer("latents_inv_std", (1.0 / sd["latents_std"].float()).view(1, 32, 1))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [1, 1, seq_t * 800]
        x = self.conv_in(waveform)
        for st in self.stages:
            for s0, c1, s2, c3 in st["res"]:
                y = c3(s2(c1(s0(x))))
                x = x + y
            x = st["down"](st["act"](x))
        x = self.conv_out(self.final_act(x))  # [1, 2048, T]

        # AttnProjection expects [1, T, 2048]
        xt = x.transpose(1, 2)  # [1, T, 2048]
        h1 = self.norm1(xt)
        qkv = self.qkv(h1).reshape(1, self.seq_t, 3, 8, 256)
        q = qkv[:, :, 0].transpose(1, 2)  # [1, 8, T, 256]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(256.0)) + self.causal_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).mean(dim=1)  # [1, T, 256]
        # adaptive_avg_pool1d(256 -> 32) is exact 8-way group mean!
        attn_pooled = attn_out.reshape(1, self.seq_t, 32, 8).mean(dim=-1)  # [1, T, 32]
        xt = self.skip_proj(self.norm3(xt)) + self.attn_proj(attn_pooled)  # [1, T, 32]

        # GeGluMlp
        m = self.mlp_norm(self.norm2(xt))
        xt = xt + self.mlp_w2(F.gelu(self.mlp_w0(m), approximate="tanh") * self.mlp_w1(m))

        # mean_proj + normalize
        z = self.mean_proj(xt.transpose(1, 2))  # [1, 32, T]
        return (z - self.latents_mean) * self.latents_inv_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seconds", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--skip-ref", action="store_true", help="Skip ComfyUI ref check (e.g. inside pulsar2 container)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sd = load_file(str(args.weights))

    ref_vae = None
    if not args.skip_ref:
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
        from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
        ref_vae = MiniMaxH3AudioVAE()
        missing, unexpected = ref_vae.load_state_dict(sd, strict=False)
        print(f"Loaded reference AudioVAE (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        ref_vae.eval()

    for sec in args.seconds:
        seq_t = sec * 40
        samples = seq_t * 800
        model = ExportableAudioEncoder(sd, seq_t=seq_t).eval()

        torch.manual_seed(42)
        wav_mono = torch.randn(1, 1, samples, dtype=torch.float32) * 0.25
        if ref_vae is not None:
            wav_stereo = torch.cat([wav_mono, wav_mono], dim=1)  # [1, 2, samples]
            with torch.no_grad():
                y_exp = model(wav_mono)
                y_ref = ref_vae.encode(wav_stereo)[:, :, 0, :]  # left channel [1, 32, T]
            cos = F.cosine_similarity(y_exp.flatten(), y_ref.flatten(), dim=0).item()
            max_err = (y_exp - y_ref).abs().max().item()
            print(f"[{sec}s / T={seq_t} / L={samples}] Exportable vs ComfyUI ref: cos={cos:.7f} max_abs_err={max_err:.2e}", flush=True)
            assert cos > 0.99999 and max_err < 1e-4

        onnx_path = args.out_dir / f"audio_encode_{sec}s.onnx"
        torch.onnx.export(
            model,
            (wav_mono,),
            str(onnx_path),
            input_names=["waveform"],
            output_names=["latent"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        # Save sample calibration npy for pulsar2 build (real synthetic speech-like mix)
        cal_dir = args.out_dir / f"cal_{sec}s"
        cal_dir.mkdir(exist_ok=True)
        for ci in range(4):
            t_arr = np.linspace(0, sec, samples, dtype=np.float32)
            sig = (0.3 * np.sin(2 * np.pi * (220 + ci * 110) * t_arr)
                   + 0.2 * np.sin(2 * np.pi * (660 + ci * 90) * t_arr)
                   + 0.1 * np.random.RandomState(ci).randn(samples).astype(np.float32))
            np.save(cal_dir / f"sample_{ci}.npy", np.clip(sig, -1.0, 1.0).reshape(1, 1, samples))
        print(f"Exported ONNX -> {onnx_path} ({onnx_path.stat().st_size / (1<<20):.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
