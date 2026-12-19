#!/usr/bin/env python3
"""Where do human tracers put the sheet surface in the CT? Mean CT profile along the hand-traced mesh normal at the
PR #2877 points (PHerc0841, not a reserved scroll; geometry only, no ink labels used). Positive t = toward the scroll
centre (inward), the direction incrop's normals point. Tells the snap step what to lock onto: the intensity peak
(sheet middle) or the steepest rise (outer face)."""
import json, sys
from pathlib import Path
import numpy as np
import zarr
from scipy import ndimage

ROOT = Path.home() / "vesuvius-3d-ink"
sys.path.insert(0, str(ROOT))
from verify_z_bounds import check  # noqa: E402

SIDE = 256
FULL = ROOT / "runs/full-0841"
origins = [tuple(int(v) for v in o) for o in
           json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx = pts["zyx"].astype(np.float64)
centre = zyx[:, 4]
inward = -(zyx[:, 5] - zyx[:, 4])  # mesh normals point outward (checked: 100%)
inward /= np.linalg.norm(inward, axis=1, keepdims=True)
owner = np.load(FULL / "sheet_check_points.npz")["owner"]
arr = zarr.open_array(str(ROOT / "data/p0841_full.zarr/0"), mode="r")
T = np.arange(-8, 8.01, 0.5)
profs = []
for ci, o in enumerate(origins):
    idx = np.where(owner == ci)[0]
    if idx.size == 0:
        continue
    check("PHerc0841_20250821151531", o[0], o[0] + SIDE)
    ct = ndimage.gaussian_filter(np.asarray(arr[o[0]:o[0] + SIDE, o[1]:o[1] + SIDE, o[2]:o[2] + SIDE], np.float32), 1.0)
    line = (centre[idx] - np.array(o))[:, None, :] + T[None, :, None] * inward[idx][:, None, :]
    p = ndimage.map_coordinates(ct, line.reshape(-1, 3).T, order=1, mode="nearest").reshape(len(idx), len(T))
    profs.append(p)
P = np.concatenate(profs)
Pz = (P - P.mean(1, keepdims=True)) / np.maximum(P.std(1, keepdims=True), 1e-6)
mean = Pz.mean(0)
grad = np.gradient(Pz, T, axis=1)
peak_t = T[np.argmax(Pz[:, 4:-4], 1) + 4]
rise_t = T[np.argmax(grad[:, 4:-4], 1) + 4]
out = {"n_points": int(len(P)), "T": T.tolist(), "mean_profile_z": np.round(mean, 3).tolist(),
       "mean_peak_offset": float(np.median(peak_t)), "mean_rise_offset": float(np.median(rise_t)),
       "peak_of_mean_profile": float(T[np.argmax(mean)]),
       "rise_of_mean_profile": float(T[np.argmax(np.gradient(mean, T))]),
       "share_peak_within_1": float(np.mean(np.abs(peak_t) <= 1)), "share_rise_within_1": float(np.mean(np.abs(rise_t) <= 1))}
(Path(__file__).parent / "calibration.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "T"}, indent=1))
