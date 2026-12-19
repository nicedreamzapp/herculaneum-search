#!/usr/bin/env python3
"""Offset-direction check (saved data only): when incrop's sheet is 1-4 voxels off the hand-traced sheet, is it
always on the same side? Sides are measured along the mesh normal AND turned into outward/inward from the scroll
centre, so a mixed normal convention can't hide a one-sided shift."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

ROOT = Path.home() / "vesuvius-3d-ink"
RUN = ROOT / "runs" / "full-0841"
SIDE = 256
origins = [tuple(int(v) for v in o) for o in
           json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx = pts["zyx"].astype(np.float64)
centre = zyx[:, 4]
normal = zyx[:, 5] - zyx[:, 4]
normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
sc = np.load(RUN / "sheet_check_points.npz")
owner, dist = sc["owner"], sc["dist"]
umb = json.loads((RUN / "incrop_out/umbilicus.json").read_text())
cyx = np.array(umb["centre_yx"], float)
radial = np.zeros_like(centre); radial[:, 1:] = centre[:, 1:] - cyx
radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
outward = np.sign((normal * radial).sum(1))  # +1: mesh normal points away from the scroll centre

T = np.arange(-6, 7)
signed = np.full(len(zyx), np.nan)
for ci, o in enumerate(origins):
    idx = np.where((owner == ci) & (dist >= 1) & (dist <= 4))[0]
    if idx.size == 0:
        continue
    vol = np.load(RUN / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32)
    line = (centre[idx] - np.array(o))[:, None, :] + T[None, :, None] * normal[idx][:, None, :]
    prof = ndimage.map_coordinates(vol, line.reshape(-1, 3).T, order=0, mode="constant").reshape(len(idx), len(T)) > 0
    # nearest sheet voxel, ties broken toward the + side
    cand = np.where(prof, np.abs(T)[None, :] - 0.1 * (T[None, :] > 0), 99)
    signed[idx] = T[cand.argmin(1)]

m = ~np.isnan(signed)
s_norm = signed[m]
s_out = signed[m] * outward[m]
lines = ["# Offset direction check, PHerc0841 (2026-12-16)", "",
         f"Points where incrop's sheet is 1-4 voxels off: {int(m.sum())}", "",
         "Along the mesh normal (+ = the side the normal points to):"]
for v in range(-4, 5):
    if v:
        lines.append(f"  {v:+d}: {np.mean(s_norm == v) * 100:5.1f}%")
lines += [f"  share on + side: {np.mean(s_norm > 0) * 100:.1f}%", "",
          "Outward from the scroll centre (+ = outer side):"]
for v in range(-4, 5):
    if v:
        lines.append(f"  {v:+d}: {np.mean(s_out == v) * 100:5.1f}%")
lines += [f"  share on outer side: {np.mean(s_out > 0) * 100:.1f}%",
          f"  mean signed offset (outward): {s_out.mean():+.2f} voxels",
          f"  mesh normals pointing outward overall: {np.mean(outward > 0) * 100:.1f}%"]
for d in (1, 2, 3, 4):
    k = np.abs(s_out) == d
    if k.sum():
        lines.append(f"  |offset|={d}: {int(k.sum())} pts, {np.mean(s_out[k] > 0) * 100:.0f}% outer side")
text = "\n".join(lines) + "\n"
(RUN / "offset_check.md").write_text(text)
print(text)
