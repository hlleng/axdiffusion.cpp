#!/usr/bin/env python3
"""Generate deterministic Stage 3C Ref2VA test assets:
  1. white_model_orbit_3s.mp4: 864x480 @ 24fps, 73 frames (~3.04s)
     Clean untextured grey/white 3D clay humanoid mannequin standing & turning
     gracefully in a gridded studio room with smooth cinematic camera orbit/dolly.
     Rendered with exact analytical ray-primitive intersection, 3-point studio
     lighting, soft cast shadows, hemisphere bounce, and 2x2 SSAA.
  2. ref_audio_cafe_3s.wav: 32 kHz stereo, 3.0s (96000 samples/ch, 16-bit PCM)
     Pleasant acoustic/cafe ambience + gentle voice-like harmonic motif.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import subprocess
import wave
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


def rot_y(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]], dtype=np.float32)


def rot_x(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]], dtype=np.float32)


def rot_z(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], dtype=np.float32)


def smoothstep(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def build_mannequin(u: float):
    """Return list of primitives for frame progress u in [0, 1].
    Each primitive is either:
      ('capsule', a[3], b[3], r_a, r_b)  -- approximated smoothly via capsule or sphere
      ('sphere', center[3], radius)
      ('ellipsoid', center[3], radii[3], R_mat[3,3])
    Height ~ 1.74m, feet cleanly planted on y = 0.
    """
    # Graceful turning + subtle poised gesture
    yaw_body = math.radians(-22.0 + 44.0 * smoothstep(u))
    yaw_upper = yaw_body + math.radians(10.0 * math.sin(math.pi * u))
    yaw_head = yaw_upper + math.radians(14.0 * math.sin(math.pi * u - 0.35))
    pitch_head = math.radians(4.0 * math.sin(2.0 * math.pi * u))
    breathe = 0.008 * math.sin(2.0 * math.pi * u)

    def place_body(p):
        return rot_y(np.array(p, dtype=np.float32), yaw_body)

    def place_upper(p, pivot):
        v = np.array(p, dtype=np.float32) - pivot
        return pivot + rot_y(v, yaw_upper - yaw_body)

    # Pelvis pivot
    pelvis_c = np.array([0.0, 0.91, 0.0], dtype=np.float32)
    waist_c = np.array([0.0, 1.04, 0.0], dtype=np.float32)
    chest_c = np.array([0.0, 1.27 + breathe, 0.0], dtype=np.float32)
    neck_base = np.array([0.0, 1.44 + breathe, 0.0], dtype=np.float32)
    head_c = np.array([0.0, 1.60 + breathe, 0.015], dtype=np.float32)

    # Rotate upper torso / head around waist
    def up(p):
        v = np.array(p, dtype=np.float32)
        v = rot_y(v - waist_c, yaw_upper) + waist_c
        return v

    def lo(p):
        return rot_y(np.array(p, dtype=np.float32), yaw_body)

    # Rotation matrices for ellipsoids
    def mat_y(ang):
        c, s = math.cos(ang), math.sin(ang)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

    def mat_yx(yaw, pitch):
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        return ry @ rx

    R_body = mat_y(yaw_body)
    R_upper = mat_y(yaw_upper)
    R_head = mat_yx(yaw_head, pitch_head)

    prims = []
    # Head + subtle jawline + nose ridge (for clear facing direction!)
    hc = up([0.0, 1.605 + breathe, 0.01])
    prims.append(("ellipsoid", hc, np.array([0.088, 0.118, 0.102], dtype=np.float32), R_head))
    # Nose bridge + brow hint on +Z face of head
    nose_c = hc + R_head @ np.array([0.0, -0.008, 0.102], dtype=np.float32)
    prims.append(("ellipsoid", nose_c, np.array([0.018, 0.028, 0.024], dtype=np.float32), R_head))
    chin_c = hc + R_head @ np.array([0.0, -0.072, 0.055], dtype=np.float32)
    prims.append(("ellipsoid", chin_c, np.array([0.048, 0.042, 0.052], dtype=np.float32), R_head))
    # Neck
    prims.append(("capsule", up([0.0, 1.43 + breathe, 0.0]), up([0.0, 1.52 + breathe, 0.005]), 0.052))

    # Torso: sculpted ribcage + tapered waist + pelvis
    prims.append(("ellipsoid", up([0.0, 1.29 + breathe, 0.0]), np.array([0.175, 0.165, 0.112], dtype=np.float32), R_upper))
    prims.append(("ellipsoid", up([0.0, 1.12 + breathe * 0.5, 0.0]), np.array([0.132, 0.125, 0.095], dtype=np.float32), R_upper))
    prims.append(("ellipsoid", lo([0.0, 0.94, 0.0]), np.array([0.158, 0.115, 0.108], dtype=np.float32), R_body))
    # Collar / shoulder bar
    sh_l = up([-0.195, 1.38 + breathe, 0.0])
    sh_r = up([0.195, 1.38 + breathe, 0.0])
    prims.append(("capsule", sh_l, sh_r, 0.068))
    prims.append(("sphere", sh_l, 0.064))
    prims.append(("sphere", sh_r, 0.064))

    # Left arm: poised relaxed curve with gentle sway
    sway_l = math.sin(math.pi * u)
    el_l = up([-0.245 - 0.02 * sway_l, 1.11 + breathe, -0.03 + 0.04 * sway_l])
    wr_l = up([-0.225 - 0.03 * sway_l, 0.86 + breathe, 0.06 + 0.06 * sway_l])
    hd_l = wr_l + R_upper @ np.array([0.0, -0.075, 0.035], dtype=np.float32)
    prims.append(("capsule", sh_l, el_l, 0.047))
    prims.append(("sphere", el_l, 0.044))
    prims.append(("capsule", el_l, wr_l, 0.038))
    prims.append(("ellipsoid", hd_l, np.array([0.032, 0.065, 0.026], dtype=np.float32), R_upper))

    # Right arm: graceful expressive gesture (slightly lifted forearm as mannequin turns)
    lift_r = smoothstep(u)
    el_r = up([0.245 + 0.03 * lift_r, 1.12 + 0.04 * lift_r + breathe, 0.02 + 0.06 * lift_r])
    wr_r = up([0.215 + 0.05 * lift_r, 0.93 + 0.17 * lift_r + breathe, 0.14 + 0.13 * lift_r])
    hd_r = wr_r + R_upper @ np.array([-0.01, 0.02 + 0.04 * lift_r, 0.065], dtype=np.float32)
    prims.append(("capsule", sh_r, el_r, 0.047))
    prims.append(("sphere", el_r, 0.044))
    prims.append(("capsule", el_r, wr_r, 0.038))
    prims.append(("ellipsoid", hd_r, np.array([0.032, 0.055, 0.036], dtype=np.float32), R_upper))

    # Legs (natural contrapposto stance, grounded on y = 0)
    hip_l = lo([-0.098, 0.89, 0.0])
    hip_r = lo([0.098, 0.89, 0.0])
    knee_l = lo([-0.108, 0.48, 0.025])
    knee_r = lo([0.115, 0.48, -0.015])
    ank_l = lo([-0.112, 0.07, -0.01])
    ank_r = lo([0.125, 0.07, -0.035])
    toe_l = lo([-0.118, 0.038, 0.125])
    toe_r = lo([0.138, 0.038, 0.098])

    for hip, knee, ank, toe in [(hip_l, knee_l, ank_l, toe_l), (hip_r, knee_r, ank_r, toe_r)]:
        prims.append(("sphere", hip, 0.074))
        prims.append(("capsule", hip, knee, 0.068))
        prims.append(("sphere", knee, 0.056))
        prims.append(("capsule", knee, ank, 0.050))
        prims.append(("sphere", ank, 0.042))
        prims.append(("capsule", ank, toe, 0.038))

    return prims


def intersect_primitives(ro: np.ndarray, rd: np.ndarray, prims, shadow_only: bool = False):
    """Vectorized ray-primitive intersection.
    ro: [3] or [N, 3], rd: [N, 3] unit vectors.
    Returns (t_min [N], normals [N, 3]) or hit_mask [N] if shadow_only.
    """
    n = rd.shape[0]
    t_best = np.full(n, 1e9, dtype=np.float32)
    if not shadow_only:
        n_best = np.zeros((n, 3), dtype=np.float32)
    else:
        hit_any = np.zeros(n, dtype=bool)

    for prim in prims:
        kind = prim[0]
        if kind == "sphere":
            c, r = prim[1], prim[2]
            oc = ro - c  # [3] or [N,3]
            b = np.sum(oc * rd, axis=-1)
            c_val = np.sum(oc * oc, axis=-1) - r * r
            disc = b * b - c_val
            m = disc > 0.0
            if not np.any(m):
                continue
            t = -b[m] - np.sqrt(disc[m])
            ok = (t > 1e-4) & (t < t_best[m])
            if not np.any(ok):
                continue
            idx = np.flatnonzero(m)[ok]
            t_hit = t[ok]
            if shadow_only:
                hit_any[idx] = True
                t_best[idx] = t_hit
            else:
                t_best[idx] = t_hit
                p = (ro[idx] if ro.ndim == 2 else ro) + rd[idx] * t_hit[:, None]
                n_best[idx] = (p - c) / r

        elif kind == "ellipsoid":
            c, rad, R = prim[1], prim[2], prim[3]
            inv_r = 1.0 / rad
            # Transform ray into ellipsoid local unit-sphere space: q = R^T (p - c) / rad
            oc = ro - c
            if oc.ndim == 1:
                ro_l = (oc @ R) * inv_r  # [3]
            else:
                ro_l = (oc @ R) * inv_r  # [N, 3]
            rd_l = (rd @ R) * inv_r  # [N, 3]
            a = np.sum(rd_l * rd_l, axis=-1)
            b = np.sum(ro_l * rd_l, axis=-1)
            cv = np.sum(ro_l * ro_l, axis=-1) - 1.0
            disc = b * b - a * cv
            m = disc > 0.0
            if not np.any(m):
                continue
            t = (-b[m] - np.sqrt(disc[m])) / a[m]
            ok = (t > 1e-4) & (t < t_best[m])
            if not np.any(ok):
                continue
            idx = np.flatnonzero(m)[ok]
            t_hit = t[ok]
            if shadow_only:
                hit_any[idx] = True
                t_best[idx] = t_hit
            else:
                t_best[idx] = t_hit
                p_l = (ro_l[idx] if ro_l.ndim == 2 else ro_l) + rd_l[idx] * t_hit[:, None]
                n_l = p_l * inv_r
                n_w = n_l @ R.T
                n_w /= np.linalg.norm(n_w, axis=-1, keepdims=True) + 1e-8
                n_best[idx] = n_w

        elif kind == "capsule":
            pa, pb, r = prim[1], prim[2], prim[3]
            ba = pb - pa
            baba = float(np.dot(ba, ba))
            oa = ro - pa
            bard = rd @ ba  # [N]
            baoa = oa @ ba if oa.ndim == 2 else float(np.dot(oa, ba))
            rdoa = np.sum(rd * oa, axis=-1)
            oaoa = np.sum(oa * oa, axis=-1)

            a = baba - bard * bard
            b = baba * rdoa - baoa * bard
            cv = baba * oaoa - baoa * baoa - r * r * baba
            disc = b * b - a * cv

            # Cylinder body
            m = (disc > 0.0) & (a > 1e-7)
            if np.any(m):
                t = (-b[m] - np.sqrt(disc[m])) / a[m]
                baoa_m = baoa[m] if isinstance(baoa, np.ndarray) else baoa
                y = baoa_m + t * bard[m]
                ok = (t > 1e-4) & (t < t_best[m]) & (y > 0.0) & (y < baba)
                if np.any(ok):
                    idx = np.flatnonzero(m)[ok]
                    t_hit = t[ok]
                    if shadow_only:
                        hit_any[idx] = True
                        t_best[idx] = t_hit
                    else:
                        t_best[idx] = t_hit
                        h = np.clip(y[ok] / baba, 0.0, 1.0)
                        p = (ro[idx] if ro.ndim == 2 else ro) + rd[idx] * t_hit[:, None]
                        n_best[idx] = (p - pa - h[:, None] * ba) / r

            # End caps (two spheres at pa and pb)
            for cap_c in (pa, pb):
                oc = ro - cap_c
                cb = np.sum(oc * rd, axis=-1)
                cc = np.sum(oc * oc, axis=-1) - r * r
                cdisc = cb * cb - cc
                cm = cdisc > 0.0
                if not np.any(cm):
                    continue
                ct = -cb[cm] - np.sqrt(cdisc[cm])
                cok = (ct > 1e-4) & (ct < t_best[cm])
                if not np.any(cok):
                    continue
                idx = np.flatnonzero(cm)[cok]
                t_hit = ct[cok]
                if shadow_only:
                    hit_any[idx] = True
                    t_best[idx] = t_hit
                else:
                    t_best[idx] = t_hit
                    p = (ro[idx] if ro.ndim == 2 else ro) + rd[idx] * t_hit[:, None]
                    n_best[idx] = (p - cap_c) / r

    if shadow_only:
        return hit_any
    return t_best, n_best


def render_frame(args):
    frame_idx, num_frames, width, height, ssaa = args
    u = frame_idx / max(1, num_frames - 1)
    su = smoothstep(u)

    # Smooth cinematic studio camera orbit + gentle dolly-in
    az = math.radians(-26.0 + 52.0 * su)
    dist = 3.35 - 0.35 * su
    cam_y = 1.14 + 0.08 * math.sin(math.pi * u)
    ro = np.array([dist * math.sin(az), cam_y, dist * math.cos(az)], dtype=np.float32)
    target = np.array([0.0, 0.96, 0.0], dtype=np.float32)

    fwd = target - ro
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    W = width * ssaa
    H = height * ssaa
    aspect = W / H
    fov_y = math.radians(38.0)
    scale_y = math.tan(fov_y * 0.5)
    scale_x = scale_y * aspect

    xs = (np.arange(W, dtype=np.float32) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (np.arange(H, dtype=np.float32) + 0.5) / H * 2.0
    gx, gy = np.meshgrid(xs, ys)
    rd = (
        fwd[None, None, :]
        + (gx * scale_x)[:, :, None] * right[None, None, :]
        + (gy * scale_y)[:, :, None] * up[None, None, :]
    ).reshape(-1, 3)
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)

    prims = build_mannequin(u)

    # Quick AABB bounding box cull for mannequin rays (huge speedup!)
    # Mannequin stays within [-0.55, 0.55] x [0.0, 1.85] x [-0.55, 0.55]
    bmin = np.array([-0.55, -0.02, -0.55], dtype=np.float32)
    bmax = np.array([0.55, 1.85, 0.55], dtype=np.float32)
    inv_rd = 1.0 / np.where(np.abs(rd) < 1e-8, 1e-8, rd)
    t0 = (bmin - ro) * inv_rd
    t1 = (bmax - ro) * inv_rd
    tmin_b = np.max(np.minimum(t0, t1), axis=-1)
    tmax_b = np.min(np.maximum(t0, t1), axis=-1)
    box_hit = (tmax_b > np.maximum(tmin_b, 0.0))

    n_pix = rd.shape[0]
    t_man = np.full(n_pix, 1e9, dtype=np.float32)
    n_man = np.zeros((n_pix, 3), dtype=np.float32)
    if np.any(box_hit):
        idx_b = np.flatnonzero(box_hit)
        tm, nm = intersect_primitives(ro, rd[idx_b], prims, shadow_only=False)
        t_man[idx_b] = tm
        n_man[idx_b] = nm

    # Studio backdrop gradient (clean neutral grey cyclorama)
    sky_t = np.clip(rd[:, 1] * 0.85 + 0.45, 0.0, 1.0)
    bg_bot = np.array([0.74, 0.75, 0.77], dtype=np.float32)
    bg_top = np.array([0.52, 0.55, 0.59], dtype=np.float32)
    col = bg_bot[None, :] * (1.0 - sky_t[:, None]) + bg_top[None, :] * sky_t[:, None]

    # Floor plane y = 0
    floor_m = rd[:, 1] < -1e-4
    t_floor = np.full(n_pix, 1e9, dtype=np.float32)
    t_floor[floor_m] = -ro[1] / rd[floor_m, 1]
    floor_vis = floor_m & (t_floor > 0.0) & (t_floor < t_man)

    # Studio lighting directions
    l_key = np.array([-0.55, 0.72, 0.42], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([0.68, 0.35, 0.64], dtype=np.float32)
    l_fill /= np.linalg.norm(l_fill)
    l_rim = np.array([0.45, 0.55, -0.70], dtype=np.float32)
    l_rim /= np.linalg.norm(l_rim)

    if np.any(floor_vis):
        fidx = np.flatnonzero(floor_vis)
        tf = t_floor[fidx]
        pf = ro[None, :] + rd[fidx] * tf[:, None]
        fx, fz = pf[:, 0], pf[:, 2]

        # Crisp studio perspective grid (major 0.5m lines, minor 0.25m lines, origin axes)
        dist_f = np.sqrt(fx * fx + fz * fz)
        fade = np.exp(-0.022 * dist_f * dist_f)

        # Anti-aliased line width scaled slightly with distance
        lw_maj = 0.009 + 0.0018 * tf
        lw_min = 0.005 + 0.0012 * tf
        gx_maj = np.abs(((fx + 0.25) % 0.5) - 0.25)
        gz_maj = np.abs(((fz + 0.25) % 0.5) - 0.25)
        maj = np.maximum(
            np.clip(1.0 - gx_maj / lw_maj, 0.0, 1.0),
            np.clip(1.0 - gz_maj / lw_maj, 0.0, 1.0),
        )
        gx_min = np.abs(((fx + 0.125) % 0.25) - 0.125)
        gz_min = np.abs(((fz + 0.125) % 0.25) - 0.125)
        mino = np.maximum(
            np.clip(1.0 - gx_min / lw_min, 0.0, 1.0),
            np.clip(1.0 - gz_min / lw_min, 0.0, 1.0),
        )

        # Checker subtlety + grid lines
        chk = ((np.floor(fx * 2.0) + np.floor(fz * 2.0)) % 2.0) * 0.025
        base_f = np.array([0.78, 0.79, 0.81], dtype=np.float32)[None, :] - chk[:, None]
        grid_col = np.array([0.42, 0.44, 0.48], dtype=np.float32)[None, :]
        minor_col = np.array([0.62, 0.64, 0.67], dtype=np.float32)[None, :]

        # Subtle origin circle marker under mannequin
        ring = np.clip(1.0 - np.abs(dist_f - 0.65) / (0.012 + 0.002 * tf), 0.0, 1.0)
        line_mix = np.clip(maj * 0.72 + mino * 0.28 + ring * 0.55, 0.0, 1.0) * fade
        f_albedo = base_f * (1.0 - line_mix[:, None]) + grid_col * (maj * fade)[:, None] * 0.72 + minor_col * ((line_mix - maj * fade * 0.72).clip(0.0, 1.0))[:, None]
        f_albedo = base_f * (1.0 - line_mix[:, None]) + grid_col * line_mix[:, None]

        # Soft floor shadow (3-sample penumbra towards key light + soft contact AO under feet)
        near_man = (fx > -2.5) & (fx < 2.5) & (fz > -2.5) & (fz < 2.5)
        sh = np.ones(fidx.shape[0], dtype=np.float32)
        if np.any(near_man):
            sidx = np.flatnonzero(near_man)
            sp = pf[sidx] + np.array([0.0, 0.002, 0.0], dtype=np.float32)
            offsets = [
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.04, 0.0, -0.03], dtype=np.float32),
                np.array([-0.04, 0.0, 0.03], dtype=np.float32),
                np.array([0.02, 0.0, 0.04], dtype=np.float32),
            ]
            occ = np.zeros(sidx.shape[0], dtype=np.float32)
            for off in offsets:
                ld = l_key + off
                ld /= np.linalg.norm(ld)
                lds = np.broadcast_to(ld, sp.shape).copy()
                occ += intersect_primitives(sp, lds, prims, shadow_only=True).astype(np.float32)
            sh[sidx] = 1.0 - 0.34 * (occ / len(offsets))

        # Contact AO right beneath feet
        ao = 1.0 - 0.28 * np.exp(-dist_f * dist_f / 0.14)
        f_lit = f_albedo * (sh * ao)[:, None]

        # Smooth cyclorama fog blending floor seamlessly into backdrop
        fog = np.clip(np.exp(-0.011 * dist_f * dist_f), 0.0, 1.0)
        col[fidx] = f_lit * fog[:, None] + col[fidx] * (1.0 - fog[:, None])

    # Shade mannequin (clean untextured matte white-grey clay material)
    man_vis = t_man < 1e8
    if np.any(man_vis):
        midx = np.flatnonzero(man_vis)
        p = ro[None, :] + rd[midx] * t_man[midx, None]
        n = n_man[midx]
        v = -rd[midx]

        nd_key = np.clip(n @ l_key, 0.0, 1.0)
        nd_fill = np.clip(n @ l_fill, 0.0, 1.0)
        nd_rim = np.clip(n @ l_rim, 0.0, 1.0)
        # Soft wrap diffuse for realistic studio clay look
        wrap_key = np.clip((n @ l_key + 0.18) / 1.18, 0.0, 1.0)
        # Subtle clay specular (roughness ~0.55)
        h_key = l_key[None, :] + v
        h_key /= np.linalg.norm(h_key, axis=-1, keepdims=True) + 1e-8
        spec = np.power(np.clip(np.sum(n * h_key, axis=-1), 0.0, 1.0), 22.0) * 0.14
        # Fresnel rim highlight for sculptural 3D separation
        fresnel = np.power(np.clip(1.0 - np.sum(n * v, axis=-1), 0.0, 1.0), 3.0)

        # Self-shadowing towards key light
        sp = p + n * 0.004
        lds = np.broadcast_to(l_key, sp.shape).copy()
        self_occ = intersect_primitives(sp, lds, prims, shadow_only=True).astype(np.float32)
        vis_key = 1.0 - 0.55 * self_occ

        # Hemisphere ambient (soft studio ceiling + warm floor bounce)
        hemi = 0.5 + 0.5 * n[:, 1]
        amb = (
            np.array([0.24, 0.25, 0.27], dtype=np.float32)[None, :] * (1.0 - hemi[:, None])
            + np.array([0.34, 0.35, 0.37], dtype=np.float32)[None, :] * hemi[:, None]
        )
        # Height AO near floor
        height_ao = 0.82 + 0.18 * np.clip(p[:, 1] / 0.35, 0.0, 1.0)

        clay_albedo = np.array([0.90, 0.90, 0.91], dtype=np.float32)[None, :]
        key_col = np.array([0.82, 0.80, 0.78], dtype=np.float32)[None, :]
        fill_col = np.array([0.26, 0.28, 0.32], dtype=np.float32)[None, :]
        rim_col = np.array([0.38, 0.40, 0.44], dtype=np.float32)[None, :]

        lit = (
            clay_albedo * (
                amb * height_ao[:, None]
                + key_col * (wrap_key * vis_key)[:, None]
                + fill_col * nd_fill[:, None]
            )
            + rim_col * (nd_rim * 0.45 + fresnel * 0.28)[:, None]
            + spec[:, None] * vis_key[:, None]
        )
        col[midx] = lit

    # Mild filmic tone mapping + sRGB gamma
    col = col / (col + 0.62) * 1.48
    col = np.clip(col, 0.0, 1.0)
    col = np.power(col, 1.0 / 2.2)

    img = col.reshape(H, W, 3)
    if ssaa > 1:
        img = img.reshape(height, ssaa, width, ssaa, 3).mean(axis=(1, 3))
    return (np.clip(img * 255.0 + 0.5, 0, 255)).astype(np.uint8)


def generate_video(out_mp4: Path, width: int = 864, height: int = 480, fps: int = 24, num_frames: int = 73, ssaa: int = 2, workers: int = 32):
    tasks = [(i, num_frames, width, height, ssaa) for i in range(num_frames)]
    with mp.Pool(processes=min(workers, num_frames)) as pool:
        frames = pool.map(render_frame, tasks)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {err.decode('utf-8', 'replace')}")
    print(f"[VIDEO] Wrote {out_mp4} ({width}x{height} @ {fps}fps, {num_frames} frames, {out_mp4.stat().st_size/1024:.1f} KiB)", flush=True)


def generate_audio(out_wav: Path, sr: int = 32000, duration_s: float = 3.0):
    """Synthesize clean pleasant 32 kHz stereo acoustic/cafe ambience + gentle voice-like harmonic motif."""
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.RandomState(2026)

    # 1. Warm cafe room tone: pink/brown-filtered stereo ambience (gentle murmur feel)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    def shaped_noise(seed_offset: int, f_lo: float, f_hi: float, slope: float = 1.1):
        r = np.random.RandomState(2026 + seed_offset)
        spec = np.fft.rfft(r.randn(n))
        bp = np.where((freqs >= f_lo) & (freqs <= f_hi), 1.0 / np.power(np.maximum(freqs, 40.0) / 100.0, slope), 0.0)
        # Soft roll-off
        bp *= 1.0 / (1.0 + np.power(freqs / f_hi, 4.0))
        y = np.fft.irfft(spec * bp, n=n)
        y /= np.std(y) + 1e-9
        return y

    room_l = 0.022 * shaped_noise(1, 70.0, 2600.0, 1.15)
    room_r = 0.022 * shaped_noise(2, 70.0, 2600.0, 1.15)
    # Slow breathing amplitude modulation like distant cafe background
    mod_l = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.45 * t + 0.3)
    mod_r = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.38 * t + 1.4)
    left = room_l * mod_l
    right = room_r * mod_r

    # 2. Gentle warm acoustic guitar / electric-piano arpeggio (Cmaj9 -> Am7 -> Fmaj7 -> G6)
    chords = [
        (0.05, [261.63, 329.63, 392.00, 493.88, 587.33], -0.18),  # Cmaj9
        (0.80, [220.00, 261.63, 329.63, 392.00, 493.88], 0.15),   # Am9
        (1.55, [174.61, 220.00, 261.63, 329.63, 392.00], -0.12),  # Fmaj9
        (2.25, [196.00, 246.94, 293.66, 392.00, 440.00], 0.18),   # G6
    ]
    for t0, notes, pan in chords:
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        for ni, f0 in enumerate(notes):
            ts = t0 + ni * 0.042
            dt = t - ts
            m = dt >= 0.0
            if not np.any(m):
                continue
            dtm = dt[m]
            # Plucked acoustic body envelope
            env = (1.0 - np.exp(-dtm / 0.008)) * np.exp(-dtm / (0.65 - 0.05 * ni))
            # Rich warm overtones with faster high-harmonic decay
            sig = (
                1.00 * np.sin(2.0 * np.pi * f0 * dtm)
                + 0.42 * np.exp(-dtm / 0.28) * np.sin(2.0 * np.pi * 2.0 * f0 * dtm)
                + 0.16 * np.exp(-dtm / 0.14) * np.sin(2.0 * np.pi * 3.0 * f0 * dtm)
                + 0.06 * np.exp(-dtm / 0.07) * np.sin(2.0 * np.pi * 4.0 * f0 * dtm)
            ) * env * 0.075
            # Slight stereo micro-delay for lush acoustic width
            left[m] += sig * gl
            right[m] += sig * gr

    # 3. Gentle voice-like formant harmonic motif (3 expressive sung/hummed phrases)
    # Using glottal harmonic source shaped by vocal formants F1, F2, F3
    phrases = [
        (0.28, 0.85, 293.66, 329.63, (520.0, 1180.0, 2550.0)),   # warm "ah-oh" rise
        (1.22, 0.78, 329.63, 293.66, (440.0, 1520.0, 2650.0)),   # gentle "eh-mm"
        (2.08, 0.72, 261.63, 293.66, (480.0, 1080.0, 2480.0)),   # resolving warm hum
    ]
    voice = np.zeros(n, dtype=np.float64)
    for t0, dur, f_start, f_end, formants in phrases:
        m = (t >= t0) & (t < t0 + dur)
        if not np.any(m):
            continue
        tm = t[m] - t0
        u = tm / dur
        # Smooth pitch glide + gentle natural vibrato (5.2 Hz)
        f_inst = f_start + (f_end - f_start) * (u * u * (3.0 - 2.0 * u))
        f_inst *= 1.0 + 0.009 * np.sin(2.0 * np.pi * 5.2 * tm) * np.sin(np.pi * u)
        phase = np.cumsum(2.0 * np.pi * f_inst / sr)
        env = np.power(np.sin(np.pi * u), 0.75) * (1.0 - np.exp(-tm / 0.035))

        # Sum harmonics weighted by Gaussian formant envelopes
        ph_sig = np.zeros_like(tm)
        bw = (95.0, 140.0, 220.0)
        for k in range(1, 16):
            fk = k * f_inst
            w = 0.0
            for fi, bwi in zip(formants, bw):
                w += np.exp(-0.5 * ((fk - fi) / bwi) ** 2)
            # Tilt -6dB/oct
            w *= 1.0 / (k ** 0.75)
            ph_sig += w * np.sin(k * phase)
        ph_sig /= np.max(np.abs(ph_sig)) + 1e-9
        voice[m] += ph_sig * env * 0.24

    # Place voice gently near center with subtle studio stereo spread (3ms Haas delay)
    delay = int(0.003 * sr)
    left += voice * 0.74
    right += voice * 0.70
    right[delay:] += voice[:-delay] * 0.14
    left[delay:] += voice[:-delay] * 0.08

    # 4. Subtle realistic cafe ceramic cup clink at t = 1.08s and t = 2.48s
    for tc, pan_c, amp_c in [(1.08, 0.45, 0.045), (2.48, -0.38, 0.032)]:
        dt = t - tc
        m = (dt >= 0.0) & (dt < 0.25)
        dtm = dt[m]
        clink = (
            np.sin(2.0 * np.pi * 2840.0 * dtm) * np.exp(-dtm / 0.028)
            + 0.65 * np.sin(2.0 * np.pi * 4310.0 * dtm) * np.exp(-dtm / 0.018)
            + 0.30 * np.sin(2.0 * np.pi * 6120.0 * dtm) * np.exp(-dtm / 0.011)
        ) * amp_c
        left[m] += clink * math.sqrt(0.5 * (1.0 - pan_c))
        right[m] += clink * math.sqrt(0.5 * (1.0 + pan_c))

    # Smooth 50ms fade-in/out & normalize to -3 dBFS
    fade_n = int(0.05 * sr)
    win = np.ones(n, dtype=np.float64)
    win[:fade_n] = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, fade_n)) ** 2
    win[-fade_n:] = np.sin(0.5 * np.pi * np.linspace(1.0, 0.0, fade_n)) ** 2
    stereo = np.stack([left * win, right * win], axis=-1)
    peak = np.max(np.abs(stereo)) + 1e-9
    stereo = stereo * (0.7079 / peak)  # -3 dBFS

    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    print(f"[AUDIO] Wrote {out_wav} ({sr} Hz stereo, {duration_s:.2f}s, {n} samples/ch, {out_wav.stat().st_size/1024:.1f} KiB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("./ref2va_inputs"))
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    generate_audio(args.out_dir / "ref_audio_cafe_3s.wav")
    generate_video(args.out_dir / "white_model_orbit_3s.mp4", workers=args.workers)


if __name__ == "__main__":
    main()
