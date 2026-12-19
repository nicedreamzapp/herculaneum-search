"""Why does recto put more test points 'on sheet'? Saved outputs only, same 20 cubes / points as run_compare.py."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata
ROOT = Path.home() / "vesuvius-3d-ink"; M7 = ROOT / "runs/m7"; SN = ROOT / "runs/snap"; FULL = ROOT / "runs/full-0841"
SIDE = 256
origins = [tuple(int(v) for v in o) for o in json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx, ink = pts["zyx"].astype(np.float64), pts["ink"].astype(bool)
centre = zyx[:, 4]; normal = zyx[:, 5] - zyx[:, 4]; normal /= np.linalg.norm(normal, axis=1, keepdims=True)
owner = np.load(FULL / "sheet_check_points.npz")["owner"]
sel = [tuple(int(v) for v in o) for o in json.loads((SN / "origins_20.json").read_text())]
pick = [origins.index(o) for o in sel]
def load_npz(f):
    with np.load(f) as z:
        v = np.zeros((SIDE,) * 3, np.float32)
        if "values" in z.files:
            m = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE); v[m] = z["values"]
    return v
def auc(p, n):
    r = rankdata(np.concatenate([p, n])); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
T = np.arange(-4, 5)
R = {k: {"nz": [], "prof": [], "lab": []} for k in ("ours", "recto", "incrop")}
for ci, o in zip(pick, sel):
    idx = np.where(owner == ci)[0]; o_ = np.array(o)
    vols = {"ours": load_npz(M7 / "out_avg35argus118snow/cubes" / "cube_{}_{}_{}.npz".format(*o)),
            "recto": np.load(FULL / "probs/recto" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32),
            "incrop": np.load(FULL / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32)}
    line = (centre[idx] - o_)[:, None, :] + T[None, :, None] * normal[idx][:, None, :]
    for k, v in vols.items():
        R[k]["nz"].append(float((v > 0).mean()))
        R[k]["prof"].append(ndimage.map_coordinates(v, line.reshape(-1, 3).T, order=1, mode="constant").reshape(len(idx), len(T)))
        R[k]["lab"].append(ink[idx])
for k, r in R.items():
    P = np.concatenate(r["prof"]); L = np.concatenate(r["lab"])
    nzline = (P > 0)
    am = np.abs(T[P.argmax(1)])
    print(f"{k:7s} nonzero voxels {np.mean(r['nz']):.1%} | band slots nonzero {nzline.mean():.1%} "
          f"| AUC at-point {auc(P[L,4], P[~L,4]):.3f} band-max {auc(P[L].max(1), P[~L].max(1)):.3f} "
          f"| ink pts peak offset mean {am[L].mean():.2f} vox, peak at 0: {np.mean(am[L]==0):.0%}, within 1: {np.mean(am[L]<=1):.0%}")
