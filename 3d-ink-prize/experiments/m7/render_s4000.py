#!/usr/bin/env python3
"""Picture test: flatten each pipeline's blended ink onto the 3 hand-traced PHerc0841 sheets (PR #2877 points,
row/col = pixel on the traced sheet) and stack it under the human ink label, so letters can be checked by eye.
Same blending as run_full.score (Hann-weighted, band max -4..+4). Output: runs/full-0841/pages/seg<N>.png"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
import cv2

ROOT = Path.home() / "vesuvius-3d-ink"
RUN = ROOT / "runs/full-0841"
sys.path.insert(0, str(RUN))
import run_full as rf  # noqa: E402

pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx, ink, seg, rc = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"], pts["rc"]
centre = zyx[:, 4]
M7 = ROOT / "runs/m7"
LABELS = {"avg35argus118": "current best (0.874)", "avg35argus118s04000": "fine-tuned step 4000"}
names = list(LABELS)


def load_npz(f):
    with np.load(f) as z:
        v = np.zeros((rf.SIDE,) * 3, np.float32)
        if "values" in z.files:
            mk = np.unpackbits(z["mask_bits"]).astype(bool).reshape((rf.SIDE,) * 3)
            v[mk] = z["values"]
    return v


def blended(name):
    npt = len(zyx)
    wsum, vsum = np.zeros(npt), np.zeros((npt, 9))
    for o in rf.origins():
        f = M7 / f"out_{name}/cubes" / "cube_{}_{}_{}.npz".format(*o)
        if not f.exists():
            continue
        o_ = np.array(o)
        inside = np.all((zyx >= o_) & (zyx <= o_ + rf.SIDE - 1), axis=(1, 2))
        if not inside.any():
            continue
        vol = load_npz(f)
        loc = zyx[inside] - o_
        v = ndimage.map_coordinates(vol, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2])
        w = rf.hann(centre[inside] - o_)
        idx = np.where(inside)[0]
        wsum[idx] += w
        vsum[idx] += w[:, None] * v
    out = np.full(npt, np.nan)
    cov = wsum > 0
    out[cov] = (vsum[cov] / wsum[cov][:, None]).max(1)
    return out


vals = {n: blended(n) for n in names}
cov = np.isfinite(vals[names[0]]) & np.isfinite(vals[names[1]])
out = M7 / "pages_s4000"
out.mkdir(exist_ok=True)
SCALE = 3
for s in np.unique(seg):
    m = (seg == s) & cov
    if m.sum() < 200:
        continue
    r, c = rc[m, 0], rc[m, 1]
    r0, c0 = r.min(), c.min()
    H, W = r.max() - r0 + 1, c.max() - c0 + 1
    panels = []
    for label, v in [("human ink label", ink.astype(float))] + [(LABELS[n], vals[n]) for n in names]:
        img = np.zeros((H, W), np.float32)
        x = v[m]
        lo, hi = np.percentile(x, [2, 98]) if label != "human ink label" else (0, 1)
        img[r - r0, c - c0] = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        img = cv2.resize((img * 255).astype(np.uint8), (W * SCALE, H * SCALE), interpolation=cv2.INTER_NEAREST)
        bar = np.full((28, img.shape[1]), 40, np.uint8)
        cv2.putText(bar, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
        panels.append(np.vstack([bar, img]))
    f = out / f"seg{s}.png"
    cv2.imwrite(str(f), np.hstack([np.pad(p, ((0, 0), (0, 6)), constant_values=128) for p in panels]))
    print(f, m.sum(), "points", H, "x", W)
