#!/usr/bin/env python3
"""Sheet check on the saved full-0841 incrop predictions (no model runs).

incrop writes 0 where it found no sheet, >0 on a sheet. The PR #2877 points sit on the official hand-traced mesh,
with 9 samples along the mesh normal (index 4 = on the mesh). For every labeled point (read from the crop where it
sits most centrally) we measure:
  dist      how far along the normal (voxels) incrop's nearest sheet is from the real sheet (99 = none within 4)
  crossings how many separate sheets incrop finds along the normal within +-12 voxels (tight wraps -> more)
  edge      distance from the point to the nearest crop wall (voxels)
Then ink AUC (band max, same as the benchmark) per group, so we can see whether the misses come from
sheet finding (where is the sheet) or from reading (sheet found but ink wrong).
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
RUN = ROOT / "runs" / "full-0841"
SIDE = 256
origins = [tuple(int(v) for v in o) for o in
           json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx, ink, seg = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"]
centre = zyx[:, 4]
normal = zyx[:, 5] - zyx[:, 4]
normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
NPT = len(zyx)


def auc(pos, neg):
    if len(pos) < 20 or len(neg) < 20:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# owner crop = the one where the point is most central (same as the benchmark's unblended score)
owner = np.full(NPT, -1); best = np.full(NPT, -1.0)
for ci, o in enumerate(origins):
    o_ = np.array(o)
    inside = np.all((zyx >= o_) & (zyx <= o_ + SIDE - 1), axis=(1, 2))
    w = (np.sin(np.pi * (centre[inside] - o_ + 0.5) / SIDE) ** 2).prod(-1)
    idx = np.where(inside)[0]
    b = w > best[idx]
    best[idx[b]] = w[b]; owner[idx[b]] = ci

T = np.arange(-12, 13)
dist = np.full(NPT, 99); cross = np.zeros(NPT, int); edge = np.zeros(NPT); bmax = np.zeros(NPT)
for ci, o in enumerate(origins):
    idx = np.where(owner == ci)[0]
    if idx.size == 0:
        continue
    vol = np.load(RUN / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32)
    o_ = np.array(o)
    loc = zyx[idx] - o_
    bmax[idx] = ndimage.map_coordinates(vol, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2]).max(1)
    line = (centre[idx] - o_)[:, None, :] + T[None, :, None] * normal[idx][:, None, :]
    prof = ndimage.map_coordinates(vol, line.reshape(-1, 3).T, order=0, mode="constant", cval=0).reshape(len(idx), len(T)) > 0
    near = np.where(prof[:, 8:17], np.abs(T[8:17])[None, :], 99).min(1)  # within +-4
    dist[idx] = near
    cross[idx] = (np.diff(prof.astype(int), axis=1) == 1).sum(1) + prof[:, 0]
    c = centre[idx] - o_
    edge[idx] = np.minimum(c, SIDE - 1 - c).min(1)

cov = owner >= 0
lab = ink
rows, res = [], {}


def group(name, m):
    m = m & cov
    n = int(m.sum())
    if n == 0:
        return
    rows.append(f"| {name} | {n} ({n / cov.sum() * 100:.0f}%) | {lab[m].mean():.2f} | {auc(bmax[m & lab], bmax[m & ~lab]):.3f} |")


rows += ["| Group | Points (share) | Ink share | Ink AUC |", "|---|---|---|---|"]
group("all points", np.ones(NPT, bool))
rows.append("| **Where is incrop's sheet vs the real one** | | | |")
group("on the real sheet (0 voxels off)", dist == 0)
group("1 voxel off", dist == 1)
group("2-4 voxels off", (dist >= 2) & (dist <= 4))
group("no sheet within 4 voxels (missed)", dist == 99)
rows.append("| **Distance to crop edge** | | | |")
group("edge < 16 voxels", edge < 16)
group("edge 16-48", (edge >= 16) & (edge < 48))
group("edge >= 48", edge >= 48)
rows.append("| **Sheets found along the normal, +-12 voxels (tight wraps = more)** | | | |")
group("0 sheets", cross == 0)
group("1 sheet", cross == 1)
group("2 sheets", cross == 2)
group("3+ sheets", cross >= 3)
rows.append("| **Missed-sheet rate by edge distance** | | | |")
for nm, m in (("edge < 16", edge < 16), ("edge 16-48", (edge >= 16) & (edge < 48)), ("edge >= 48", edge >= 48)):
    mm = m & cov
    rows.append(f"| {nm}: missed / 2-4 off | {int(mm.sum())} | {np.mean(dist[mm] == 99):.2f} missed | {np.mean((dist[mm] >= 2) & (dist[mm] <= 4)):.2f} off |")

segs = []
for s in np.unique(seg[cov]):
    m = cov & (seg == s)
    if m.sum() >= 200:
        segs.append((s, int(m.sum()), float(np.mean(dist[m] == 99)), float(np.mean(dist[m] <= 1)), auc(bmax[m & lab], bmax[m & ~lab])))
segs.sort(key=lambda r: r[4] if r[4] == r[4] else 9)
rows += ["", "Per traced segment (worst ink AUC first): segment, points, missed share, on-sheet (<=1 vox) share, ink AUC"]
rows += [f"- {s}: {n} pts, missed {mi:.2f}, on-sheet {on:.2f}, AUC {a:.3f}" for s, n, mi, on, a in segs]

text = "# Sheet check: incrop's sheets vs the hand-traced sheet, PHerc0841 (2026-12-16)\n\n" + "\n".join(rows) + "\n"
(RUN / "sheet_check.md").write_text(text)
np.savez_compressed(RUN / "sheet_check_points.npz", dist=dist, cross=cross, edge=edge, bmax=bmax, owner=owner)
print(text)
