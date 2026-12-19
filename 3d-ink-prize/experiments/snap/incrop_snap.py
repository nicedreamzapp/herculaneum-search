#!/usr/bin/env python3
"""incrop with a snap-to-layer step. Same CLI as incrop_3d_ink.py.

incrop finds each sheet by measuring heights along ONE mean direction for the whole cube, on a 2-voxel grid, then
smooths them (sigma 2). In curved or tightly wrapped parts that lands the sheet 1-4 voxels off (25% of points on
PHerc0841). The snap step looks along each sheet pixel's OWN normal, within +-4 voxels, for the peak of incrop's own
surface probability (same crop, same model: allowed), refines it with a parabola, smooths the shift field so the sheet
stays continuous, and only then reads the ink. Raw CT was not used: calibration showed its peaks sit within 1 voxel of
the traced sheet only ~20% of the time at 9 um.
"""
import os, sys
from pathlib import Path
import numpy as np

INCROP = Path.home() / "vesuvius-3d-ink/repos/incrop-3d-ink"
sys.path.insert(0, str(INCROP))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import incrop_3d_ink as ic  # noqa: E402

SEARCH = float(os.environ.get("SNAP_SEARCH", "4"))   # voxels each way
PRIOR = float(os.environ.get("SNAP_PRIOR", "0.02"))   # small pull toward the original position
SIGMA = float(os.environ.get("SNAP_SIGMA", "3"))      # smoothing of the shift field, in sheet pixels (~voxels)
_orig = ic.split_sheets


def _gauss(sigma):
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=ic.dev).float()
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def split_snap(band, normal):
    res = _orig(band, normal)
    if res is None:
        return None
    points, normals, masks = res
    T = torch.arange(-SEARCH, SEARCH + 0.01, 0.5, device=ic.dev)
    k2 = _gauss(SIGMA)
    new = []
    for k in range(points.shape[0]):
        p, n, m = points[k], normals[k], masks[k]
        prof = torch.stack([ic.sample(band, p + float(t) * n) for t in T], -1)  # (H, W, len(T))
        score = prof - PRIOR * T.abs()
        i = score.argmax(-1)
        lo, hi = (i - 1).clamp(min=0), (i + 1).clamp(max=len(T) - 1)
        a, b, c = [torch.gather(score, -1, j[..., None])[..., 0] for j in (lo, i, hi)]
        frac = (0.5 * (a - c) / (a - 2 * b + c).clamp(max=-1e-6)).clamp(-0.5, 0.5) * 0.5
        shift = T[i] + frac
        ok = (prof.max(-1).values > ic.BAND) & m
        num = F.conv2d((shift * ok)[None, None], k2, padding=k2.shape[-1] // 2)[0, 0]
        den = F.conv2d(ok.float()[None, None], k2, padding=k2.shape[-1] // 2)[0, 0]
        smooth = torch.where(den > 0.05, num / den.clamp(min=1e-6), torch.zeros_like(num)).clamp(-SEARCH, SEARCH)
        q = p + smooth[..., None] * n
        m2 = m & ((q >= 0) & (q <= ic.SIDE - 1)).all(-1)
        new.append((q, n, m2))
        ic.breathe()
    return tuple(torch.stack([x[j] for x in new]) for j in range(3))


ic.split_sheets = split_snap

if __name__ == "__main__":
    ic.main()
