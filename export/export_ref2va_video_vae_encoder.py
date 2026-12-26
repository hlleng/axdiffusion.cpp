#!/usr/bin/env python3
"""Export MiniMax-H3 3D Causal CNN Video VAE Encoder (EncoderFCN3D + quant_conv[:24] + norm)
to an ONNX-clean 4D-decomposed model for AX8860 NPU4 (`pulsar2 build`) and verify
numerically against ComfyUI's official `MiniMaxH3VideoVAE.encode()`.

Decomposes every `CausalConv3d(kt=3, kh=3, kw=3)` into 3 standard 2D `Conv2d` ops
(one per temporal tap) with explicit Slice+Concat reflect spatial padding and
exact causal front-zero temporal slicing, plus 4D `GroupNorm(32, C)` on `[T, C, H, W]`
(exact match to `TemporalIsolatedGroupNorm`).

Kernel IO contract (`purpose: "video-vae-encode"`):
  Input:  pixels [1, 3, 17, 256, 256] float32 (ImageNet-normalized RGB, matching image-vae-encode)
  Output: latent [1, 24, 5, 16, 16]   float32 (normalized posterior mean (mean - latents_mean) / latents_std)

Temporal chunking & spatial tiling follow `MiniMaxH3VideoVAE.encode_temporal` exactly:
  - Truncate video to N = 17*k + 5 frames (e.g. 73 = 17*4 + 5)
  - Split into ceil(N / 17) independent 17-frame clips (repeat last frame to pad tail clip to 17)
  - Spatially tile each clip into 256x256 tiles (overlap >= 64, stride multiple 16)
  - Stitch [24, 5, 16, 16] tile latents linearly across overlap regions
  - Concatenate clips along T and drop the last token_drop=3 latent frames -> T_lat = ((N - 5)//17)*5 + 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", str(Path(__file__).resolve().parents[2] / "ComfyUI")))
if COMFY_ROOT.is_dir() and str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


def reflect_pad_2d(x: torch.Tensor, spatial_pad: tuple[int, int, int, int]) -> torch.Tensor:
    """Exact replica of F.pad(x, (pl, pr, pt, pb), mode='reflect') using only Slice + Concat."""
    pl, pr, pt, pb = spatial_pad
    if pl == 1 and pr == 1:
        x = torch.cat([x[:, :, :, 1:2], x, x[:, :, :, -2:-1]], dim=3)
    elif pl == 0 and pr == 1:
        x = torch.cat([x, x[:, :, :, -2:-1]], dim=3)
    elif pl != 0 or pr != 0:
        raise ValueError(f"Unsupported horizontal reflect pad {(pl, pr)}")

    if pt == 1 and pb == 1:
        x = torch.cat([x[:, :, 1:2, :], x, x[:, :, -2:-1, :]], dim=2)
    elif pt == 0 and pb == 1:
        x = torch.cat([x, x[:, :, -2:-1, :]], dim=2)
    elif pt != 0 or pb != 0:
        raise ValueError(f"Unsupported vertical reflect pad {(pt, pb)}")
    return x


class DecomposedCausalConv3d(nn.Module):
    """Exact 2D-decomposed CausalConv3d operating on [T, C, H, W] (T >= 3)."""

    def __init__(
        self,
        weight_5d: torch.Tensor,
        bias_1d: torch.Tensor | None,
        time_stride: int = 1,
        space_stride: int = 1,
        spatial_pad: tuple[int, int, int, int] = (1, 1, 1, 1),
    ):
        super().__init__()
        w = weight_5d.float()
        c_out, c_in, kt, kh, kw = w.shape
        self.kt = kt
        self.time_stride = time_stride
        self.space_stride = space_stride
        self.spatial_pad = spatial_pad

        if kt == 1:
            assert kh == 1 and kw == 1 and time_stride == 1 and space_stride == 1
            self.conv_1x1 = nn.Conv2d(c_in, c_out, kernel_size=1, bias=(bias_1d is not None))
            self.conv_1x1.weight.data.copy_(w[:, :, 0, :, :])
            if bias_1d is not None:
                self.conv_1x1.bias.data.copy_(bias_1d.float())
        else:
            assert kt == 3 and kh == 3 and kw == 3
            self.c0 = nn.Conv2d(c_in, c_out, 3, stride=space_stride, padding=0, bias=False)
            self.c1 = nn.Conv2d(c_in, c_out, 3, stride=space_stride, padding=0, bias=False)
            self.c2 = nn.Conv2d(c_in, c_out, 3, stride=space_stride, padding=0, bias=(bias_1d is not None))
            self.c0.weight.data.copy_(w[:, :, 0, :, :])
            self.c1.weight.data.copy_(w[:, :, 1, :, :])
            self.c2.weight.data.copy_(w[:, :, 2, :, :])
            if bias_1d is not None:
                self.c2.bias.data.copy_(bias_1d.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kt == 1:
            return self.conv_1x1(x)

        xp = reflect_pad_2d(x, self.spatial_pad)
        t_len = xp.shape[0]
        if self.time_stride == 1:
            # Causal front pad = 2 zero frames:
            # out[0]   = c2(xp[0]) + b
            # out[1]   = c2(xp[1]) + b + c1(xp[0])
            # out[2:]  = c2(xp[2:]) + b + c1(xp[1:-1]) + c0(xp[:-2])
            y2 = self.c2(xp)
            y1 = self.c1(xp[:-1])
            y0 = self.c0(xp[:-2])
            out0 = y2[:1]
            out1 = y2[1:2] + y1[:1]
            out2 = y2[2:] + y1[1:] + y0
            return torch.cat([out0, out1, out2], dim=0)
        elif self.time_stride == 2:
            # Causal front pad = 2 zero frames, stride 2:
            # k = 0:    [0,       0,       xp[0]]   -> c2(xp[0]) + b
            # k >= 1:   [xp[2k-2], xp[2k-1], xp[2k]]
            y2 = self.c2(xp[0::2])
            y1 = self.c1(xp[1::2])
            y0 = self.c0(xp[0 : t_len - 2 : 2])
            return torch.cat([y2[:1], y2[1:] + y1 + y0], dim=0)
        else:
            raise ValueError(f"Unsupported time_stride={self.time_stride}")


class DecomposedGroupNorm2D(nn.Module):
    """Exact replica of nn.GroupNorm(num_groups, num_channels, eps=1e-6) using 2-stage
    AvgPool2d + ReduceMean + Rsqrt so H=W=256 tiles cleanly in AX8860 NPU4 OCM
    (bypasses AxGroupNorm's atomic-HW 8 MiB > 6.84 MiB OCM limit at 256x256x128).
    """

    def __init__(self, num_groups: int, num_channels: int, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.register_buffer("weight", weight.float().view(1, num_channels, 1, 1))
        self.register_buffer("bias", bias.float().view(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, c, h, w = x.shape
        g = self.num_groups
        cg = c // g
        # Exact spatial mean over (H, W): 2-stage AvgPool2d for clean AX8860 tiling
        if h == 256 and w == 256:
            m_c = F.avg_pool2d(F.avg_pool2d(x, 16, 16), 16, 16)
        elif h == 128 and w == 128:
            m_c = F.avg_pool2d(F.avg_pool2d(x, 16, 16), 8, 8)
        else:
            m_c = x.mean(dim=(2, 3), keepdim=True)
        m_g = m_c.reshape(t, g, cg, 1).mean(dim=2, keepdim=True)
        mean = m_g.expand(t, g, cg, 1).reshape(t, c, 1, 1)
        diff = x - mean
        sq = diff * diff
        if h == 256 and w == 256:
            v_c = F.avg_pool2d(F.avg_pool2d(sq, 16, 16), 16, 16)
        elif h == 128 and w == 128:
            v_c = F.avg_pool2d(F.avg_pool2d(sq, 16, 16), 8, 8)
        else:
            v_c = sq.mean(dim=(2, 3), keepdim=True)
        v_g = v_c.reshape(t, g, cg, 1).mean(dim=2, keepdim=True)
        inv_std = torch.rsqrt(v_g + self.eps).expand(t, g, cg, 1).reshape(t, c, 1, 1)
        return diff * (inv_std * self.weight) + self.bias


class DecomposedResnetBlock3D(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], prefix: str, decompose_gn: bool = False):
        super().__init__()
        self.norm1 = self._mk_gn(sd, f"{prefix}.norm1", decompose=decompose_gn)
        self.conv1 = DecomposedCausalConv3d(
            sd[f"{prefix}.conv1.weight"], sd[f"{prefix}.conv1.bias"],
            time_stride=1, space_stride=1, spatial_pad=(1, 1, 1, 1),
        )
        self.norm2 = self._mk_gn(sd, f"{prefix}.norm2", decompose=decompose_gn)
        self.conv2 = DecomposedCausalConv3d(
            sd[f"{prefix}.conv2.weight"], sd[f"{prefix}.conv2.bias"],
            time_stride=1, space_stride=1, spatial_pad=(1, 1, 1, 1),
        )
        sc_key = f"{prefix}.nin_shortcut.weight"
        if sc_key in sd:
            self.nin_shortcut = DecomposedCausalConv3d(
                sd[sc_key], sd.get(f"{prefix}.nin_shortcut.bias"),
                time_stride=1, space_stride=1, spatial_pad=(0, 0, 0, 0),
            )
        else:
            self.nin_shortcut = None

    @staticmethod
    def _mk_gn(sd: dict[str, torch.Tensor], prefix: str, decompose: bool = False) -> nn.Module:
        w = sd[f"{prefix}.weight"].float()
        b = sd[f"{prefix}.bias"].float()
        if decompose:
            return DecomposedGroupNorm2D(32, w.shape[0], w, b, eps=1e-6)
        gn = nn.GroupNorm(num_groups=32, num_channels=w.shape[0], eps=1e-6, affine=True)
        gn.weight.data.copy_(w)
        gn.bias.data.copy_(b)
        return gn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return h + x


class ExportableVideoEncoder3D(nn.Module):
    """Exact ONNX-clean 2D-decomposed MiniMax-H3 3D Video VAE Encoder.

    Input:  pixels [1, 3, T_clip, H, W] float32 (ImageNet-normalized)
    Output: latent [1, 24, T_out, H/16, W/16] float32 (normalized posterior mean)
    """

    def __init__(self, sd: dict[str, torch.Tensor], decompose_l0_gn: bool = True):
        super().__init__()
        space_down = (2, 2, 2, 2, 1, 1)
        time_down = (1, 2, 2, 1, 1, 1)
        num_res_blocks = 2

        self.conv_in = DecomposedCausalConv3d(
            sd["encoder.conv_in.weight"], sd["encoder.conv_in.bias"],
            time_stride=1, space_stride=1, spatial_pad=(1, 1, 1, 1),
        )

        self.levels = nn.ModuleList()
        for i_level in range(len(space_down)):
            # Level 0 at H=W=256, C=128 exceeds AX8860 OCM (8MiB > 6.84MiB) for native AxGroupNorm;
            # for tile <= 224 (e.g. 128), native AxGroupNorm fits OCM cleanly (2.0MiB at 128x128).
            blocks = nn.ModuleList([
                DecomposedResnetBlock3D(
                    sd, f"encoder.down.{i_level}.block.{i_block}",
                    decompose_gn=(decompose_l0_gn and i_level == 0),
                )
                for i_block in range(num_res_blocks)
            ])
            ds = None
            if space_down[i_level] * time_down[i_level] > 1:
                sp_pad = (0, 1, 0, 1) if space_down[i_level] == 2 else (0, 0, 0, 0)
                ds = DecomposedCausalConv3d(
                    sd[f"encoder.down.{i_level}.downsample.conv.weight"],
                    sd[f"encoder.down.{i_level}.downsample.conv.bias"],
                    time_stride=time_down[i_level],
                    space_stride=space_down[i_level],
                    spatial_pad=sp_pad,
                )
            self.levels.append(nn.ModuleDict({"blocks": blocks, "downsample": ds}))

        w_no = sd["encoder.norm_out.weight"].float()
        b_no = sd["encoder.norm_out.bias"].float()
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=w_no.shape[0], eps=1e-6, affine=True)
        self.norm_out.weight.data.copy_(w_no)
        self.norm_out.bias.data.copy_(b_no)

        self.conv_out = DecomposedCausalConv3d(
            sd["encoder.conv_out.weight"], sd["encoder.conv_out.bias"],
            time_stride=1, space_stride=1, spatial_pad=(1, 1, 1, 1),
        )

        # Fold posterior mean slice ([:24]) AND (mean - latents_mean) / latents_std into 1x1 quant_conv!
        qw = sd["quant_conv.weight"].float()[:24, :, 0, :, :]  # [24, 48, 1, 1]
        qb = sd["quant_conv.bias"].float()[:24]                # [24]
        l_mean = sd["latents_mean"].float()                    # [24]
        l_std = sd["latents_std"].float()                      # [24]
        self.quant_mean_norm = nn.Conv2d(48, 24, kernel_size=1, bias=True)
        self.quant_mean_norm.weight.data.copy_(qw / l_std.view(24, 1, 1, 1))
        self.quant_mean_norm.bias.data.copy_((qb - l_mean) / l_std)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        # pixels: [1, 3, T, H, W] -> [T, 3, H, W]
        h = pixels.squeeze(0).transpose(0, 1)
        h = self.conv_in(h)
        for lvl in self.levels:
            for blk in lvl["blocks"]:
                h = blk(h)
            if lvl["downsample"] is not None:
                h = lvl["downsample"](h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        z = self.quant_mean_norm(h)  # [T_out, 24, H/16, W/16]
        return z.transpose(0, 1).unsqueeze(0)  # [1, 24, T_out, H/16, W/16]


def build_calibration_samples(cal_dir: Path, t_clip: int, tile: int, video_path: Path | None) -> Path:
    """Create realistic ImageNet-normalized [1, 3, t_clip, tile, tile] float32 calibration samples."""
    import shutil
    tar_path = cal_dir.parent / f"cal_t{t_clip}_tile{tile}.tar"
    cal_dir.mkdir(parents=True, exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1, 1)

    samples = []
    # Sample 0: if white_model_orbit_3s.mp4 exists and ffmpeg is available, extract center tile of first 17 frames!
    if video_path is not None and video_path.exists() and shutil.which("ffmpeg"):
        import subprocess
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", f"crop={tile}:{tile}:(in_w-{tile})/2:(in_h-{tile})/2",
            "-frames:v", str(t_clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw = subprocess.check_output(cmd)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(t_clip, tile, tile, 3)
        arr = arr.astype(np.float32) / 255.0
        # [T, H, W, C] -> [1, C, T, H, W]
        arr = np.transpose(arr, (3, 0, 1, 2))[None, ...]
        samples.append(((arr - mean) / std).astype(np.float32))
        print(f"Calibration sample 0 extracted from {video_path}", flush=True)
    elif tar_path.exists() and (cal_dir / "sample_0.npy").exists():
        print(f"Reusing existing calibration tar -> {tar_path}", flush=True)
        return tar_path

    # Smooth synthetic scene with realistic luminance/color/motion distribution
    rng = np.random.RandomState(42)
    yy, xx = np.meshgrid(np.linspace(-1, 1, tile, dtype=np.float32),
                         np.linspace(-1, 1, tile, dtype=np.float32), indexing="ij")
    clip = np.zeros((1, 3, t_clip, tile, tile), dtype=np.float32)
    for t in range(t_clip):
        ph = t * 0.22
        r = 0.5 + 0.35 * np.sin(2.5 * xx + ph) * np.cos(2.0 * yy) + 0.08 * rng.randn(tile, tile)
        g = 0.48 + 0.32 * np.cos(2.0 * xx - ph * 0.7) * np.sin(2.5 * yy + ph) + 0.08 * rng.randn(tile, tile)
        b = 0.52 + 0.30 * np.sin(3.0 * (xx + yy) - ph) + 0.08 * rng.randn(tile, tile)
        rgb = np.clip(np.stack([r, g, b], axis=0), 0.0, 1.0)
        clip[0, :, t] = rgb
    samples.append(((clip - mean) / std).astype(np.float32))

    tar_path = cal_dir.parent / f"cal_t{t_clip}_tile{tile}.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i, s in enumerate(samples):
            p = cal_dir / f"sample_{i}.npy"
            np.save(p, s)
            tf.add(p, arcname=f"sample_{i}.npy")
    return tar_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--t-clip", type=int, default=17)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--verify-tile", type=int, default=64, help="Fast CPU ref check spatial size (must be mult of 16)")
    ap.add_argument("--verify-full", action="store_true", help="Also run ComfyUI ref check at full tile size")
    ap.add_argument("--skip-ref", action="store_true", help="Skip ComfyUI ref check")
    ap.add_argument(
        "--cal-video",
        type=Path,
        default=None,
        help="Optional calibration MP4 video (falls back to synthetic video clips when omitted)",
    )
    ap.add_argument("--cal-only", action="store_true", help="Only build calibration tar (run on host with ffmpeg)")
    ap.add_argument("--export-onnx", action="store_true", help="Export ONNX and pulsar2 build config")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cal_only:
        tag = f"t{args.t_clip}_tile{args.tile}"
        cal_tar = build_calibration_samples(args.out_dir / f"cal_{tag}", args.t_clip, args.tile, args.cal_video)
        print(f"Built calibration tar -> {cal_tar} ({cal_tar.stat().st_size / (1 << 20):.1f} MiB)", flush=True)
        return
    print(f"Loading weights from {args.weights} ...", flush=True)
    sd = load_file(str(args.weights))

    model = ExportableVideoEncoder3D(sd, decompose_l0_gn=(args.tile >= 128)).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Built ExportableVideoEncoder3D: {n_params / 1e6:.2f}M params", flush=True)

    if not args.skip_ref:
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

        ref_vae = MiniMaxH3VideoVAE(encoder=True, decoder=False, tiling=False, clip_length=args.t_clip, token_drop=0)
        enc_sd = {k: v.float() for k, v in sd.items()
                  if k.startswith("encoder.") or k.startswith("quant_conv.") or k in ("latents_mean", "latents_std")}
        missing, unexpected = ref_vae.load_state_dict(enc_sd, strict=False)
        print(f"Loaded official MiniMaxH3VideoVAE encoder (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        ref_vae.eval()

        check_tiles = [args.verify_tile]
        if args.verify_full and args.tile != args.verify_tile:
            check_tiles.append(args.tile)

        for sz in check_tiles:
            torch.manual_seed(42)
            # ComfyUI MiniMaxH3VideoVAE.encode expects x in [-1, 1] and applies _normalize_pixels internally
            x_m11 = torch.empty(1, 3, args.t_clip, sz, sz, dtype=torch.float32).uniform_(-1.0, 1.0)
            x_norm = ref_vae._normalize_pixels(x_m11.clone())
            with torch.no_grad():
                y_exp = model(x_norm)
                y_ref = ref_vae.encode(x_m11, device=torch.device("cpu"))
            cos = F.cosine_similarity(y_exp.flatten(), y_ref.flatten(), dim=0).item()
            max_err = (y_exp - y_ref).abs().max().item()
            mean_err = (y_exp - y_ref).abs().mean().item()
            print(
                f"[T={args.t_clip}, H=W={sz}] Decomposed vs ComfyUI EncoderFCN3D: "
                f"out_shape={tuple(y_exp.shape)} cos={cos:.7f} max_abs_err={max_err:.2e} mean_abs_err={mean_err:.2e}",
                flush=True,
            )
            assert tuple(y_exp.shape) == tuple(y_ref.shape), f"Shape mismatch {y_exp.shape} vs {y_ref.shape}"
            assert cos > 0.999999 and max_err < 1e-4, f"Accuracy check failed: cos={cos}, max_err={max_err}"

    if args.export_onnx:
        tag = f"t{args.t_clip}_tile{args.tile}"
        onnx_path = args.out_dir / f"video_encode_{tag}.onnx"
        dummy = torch.randn(1, 3, args.t_clip, args.tile, args.tile, dtype=torch.float32)
        print(f"Exporting ONNX to {onnx_path} ...", flush=True)
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["pixels"],
            output_names=["latent"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"Exported ONNX -> {onnx_path} ({onnx_path.stat().st_size / (1 << 20):.1f} MiB)", flush=True)

        cal_dir = args.out_dir / f"cal_{tag}"
        cal_tar = build_calibration_samples(cal_dir, args.t_clip, args.tile, args.cal_video)
        print(f"Built calibration tar -> {cal_tar} ({cal_tar.stat().st_size / (1 << 20):.1f} MiB)", flush=True)

        # Write pulsar2 build config (container mount /ms -> models_staging)
        rel_tar = f"/ms/{args.out_dir.name}/{cal_tar.name}"
        cfg = {
            "model_type": "ONNX",
            "npu_mode": "NPU4",
            "target_hardware": "AX8860",
            "onnx_opt": {
                "disable_transformation_check": True,
                "model_check": False,
            },
            "quant": {
                "input_configs": [
                    {
                        "tensor_name": "pixels",
                        "calibration_dataset": rel_tar,
                        "calibration_size": 1,
                        "calibration_format": "Numpy",
                    }
                ],
                "layer_configs": [
                    {
                        "start_tensor_names": ["DEFAULT"],
                        "end_tensor_names": ["DEFAULT"],
                        "data_type": "BF16",
                        "weight_data_type": "BF16",
                    }
                ],
                "calibration_method": "MinMax",
                "precision_analysis": False,
            },
            "input_processors": [
                {
                    "tensor_name": "pixels",
                    "tensor_format": "AutoColorSpace",
                    "tensor_layout": "NCHW",
                    "src_format": "AutoColorSpace",
                    "src_layout": "NCHW",
                    "src_dtype": "FP32",
                }
            ],
            "output_processors": [
                {
                    "tensor_name": "latent",
                    "output_dtype": "FP32",
                }
            ],
            "compiler": {
                "check": 0,
            },
        }
        cfg_path = args.out_dir / f"build_video_{tag}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"Wrote build config -> {cfg_path}", flush=True)


if __name__ == "__main__":
    main()
