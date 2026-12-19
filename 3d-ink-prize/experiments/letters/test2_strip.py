#!/usr/bin/env python3
"""Test 2 (strip, CPU only, saved predictions): render each traced PHerc0841 sheet at 1 voxel per pixel from the frozen
pipeline's saved cubes (runs/full-0841/probs/incrop_m7avg35argus118, Hann-blended like render_pages.py, band max over
-4..+4 along the normal), sampling along the traced mesh upsampled x5 as phase0_read.py does. No new inference, no
CT read. Writes runs/letters/test2_seg<N>.png (human label | frozen pipeline) and test2_seg<N>_prob.npy."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy import ndimage

ROOT = Path.home() / "vesuvius-3d-ink"
OUT = ROOT / "runs/letters"
sys.path.insert(0, str(ROOT / "runs/full-0841"))
import run_full as rf  # noqa: E402

NAME, UP = "incrop_m7avg35argus118", 5
pts = np.load(ROOT / "runs/2026-12-16-5cube/points.npz")
zyx_all, ink, seg, rc = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"], pts["rc"]
cubes = [(np.array(o), ROOT / "runs/full-0841/probs" / NAME / f"{rf.cname(o)}.npy") for o in rf.origins()]
cubes = [(o, f) for o, f in cubes if f.exists()]
print(len(cubes), "cubes", flush=True)

for s in (0, 1, 2):
    m = seg == s
    r, c = rc[m, 0] - rc[m, 0].min(), rc[m, 1] - rc[m, 1].min()
    H, W = r.max() + 1, c.max() + 1
    grid = np.full((H, W, 9, 3), np.nan)
    grid[r, c] = zyx_all[m]
    known = ~np.isnan(grid[..., 4, 0])
    cen = torch.from_numpy(np.nan_to_num(grid[..., 4, :]).transpose(2, 0, 1)[None]).float()
    nxt = torch.from_numpy(np.nan_to_num(grid[..., 5, :]).transpose(2, 0, 1)[None]).float()
    kn = torch.from_numpy(known[None, None].astype(np.float32))
    size = (H * UP, W * UP)
    up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=True)[0]
    k = up(kn)[0].numpy()
    cen_u = (up(cen) / np.maximum(k, 1e-6)).numpy().transpose(1, 2, 0)
    nrm_u = (up(nxt) / np.maximum(k, 1e-6)).numpy().transpose(1, 2, 0) - cen_u
    nrm_u /= np.maximum(np.linalg.norm(nrm_u, axis=-1, keepdims=True), 1e-6)
    valid = k > 0.999
    P = cen_u[valid]; N = nrm_u[valid]
    band = np.stack([P + L * N for L in range(-4, 5)], 1)  # (n, 9, 3) like the 9 traced points per pixel
    wsum, vsum = np.zeros(len(P)), np.zeros((len(P), 9))
    for o, f in cubes:
        inside = np.all((band >= o) & (band <= o + rf.SIDE - 1), axis=(1, 2))
        if not inside.any():
            continue
        vol = np.load(f).astype(np.float32)
        loc = band[inside] - o
        v = ndimage.map_coordinates(vol, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2])
        w = rf.hann(P[inside] - o)
        idx = np.where(inside)[0]
        wsum[idx] += w
        vsum[idx] += w[:, None] * v
    prob = np.full(size, np.nan, np.float32)
    cov = wsum > 0
    pv = np.full(len(P), np.nan); pv[cov] = (vsum[cov] / wsum[cov][:, None]).max(1)
    prob[valid] = pv
    np.save(OUT / f"test2_seg{s}_prob.npy", prob.astype(np.float16))
    ok = np.isfinite(prob)
    lab = np.zeros((H, W), np.float32); lab[r, c] = ink[m]
    lab = cv2.resize(lab, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
    lo, hi = np.percentile(prob[ok], [2, 98])
    pimg = np.where(ok, np.clip((np.nan_to_num(prob) - lo) / max(hi - lo, 1e-6), 0, 1), 0.25)
    panels = []
    for name, img in (("human ink label", lab), (f"frozen pipeline {NAME} (1 vox/px)", pimg)):
        x = (img * 255).astype(np.uint8)
        bar = np.full((40, x.shape[1]), 40, np.uint8)
        cv2.putText(bar, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        panels.append(np.pad(np.vstack([bar, x]), ((0, 0), (0, 8)), constant_values=128))
    cv2.imwrite(str(OUT / f"test2_seg{s}.png"), np.hstack(panels))
    print(f"seg {s}: {size[0]}x{size[1]} px, prediction covers {ok.sum() / valid.sum():.1%} of traced sheet", flush=True)
