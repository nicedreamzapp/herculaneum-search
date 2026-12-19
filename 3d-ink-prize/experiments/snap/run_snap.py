#!/usr/bin/env python3
"""Snap test: incrop+snap on the 20 PHerc0841 cubes holding the most test points, compared with plain incrop's saved
output on the SAME cubes and points (from the full run). Same scorer, same scroll centre, same settings otherwise.
Progress: runs/snap/progress.txt"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
SN = ROOT / "runs/snap"
FULL = ROOT / "runs/full-0841"
sys.path.insert(0, str(ROOT))
from verify_z_bounds import check  # noqa: E402

SIDE, VOL_ID = 256, "20250821151531"
origins = [tuple(int(v) for v in o) for o in
           json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx, ink = pts["zyx"].astype(np.float64), pts["ink"].astype(bool)
centre = zyx[:, 4]
normal = zyx[:, 5] - zyx[:, 4]
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
owner = np.load(FULL / "sheet_check_points.npz")["owner"]
counts = np.bincount(owner[owner >= 0], minlength=len(origins))
pick = [int(i) for i in np.argsort(-counts)[:20]]
sel = [origins[i] for i in pick]
for o in sel:
    check(f"PHerc0841_{VOL_ID}", o[0], o[0] + SIDE)
(SN / "origins_20.json").write_text(json.dumps([list(o) for o in sel]))
umb = json.loads((FULL / "incrop_out/umbilicus.json").read_text())
(SN / "umbilicus_full.json").write_text(json.dumps({"centre_yx": umb["centre_yx"]}))

out = SN / "snap_out"
cmd = [str(ROOT / ".venv/bin/python"), str(SN / "incrop_snap.py"), "--volume", str(ROOT / "data/p0841_full.zarr"),
       "--volume-id", VOL_ID, "--voxel-um", "9.366", "--origins", str(SN / "origins_20.json"), "--out", str(out),
       "--device", "mps", "--villa", str(ROOT / "repos/villa"), "--umbilicus", str(SN / "umbilicus_full.json")]
t0 = time.time()
p = subprocess.Popen(cmd, stdout=open(SN / "snap.log", "a"), stderr=subprocess.STDOUT, cwd=str(ROOT / "repos/incrop-3d-ink"))
while p.poll() is None:
    k = len(list((out / "cubes").glob("*.npz"))) if (out / "cubes").exists() else 0
    eta = (time.time() - t0) / max(k, 1) * (20 - k) / 60 if k else -1
    (SN / "progress.txt").write_text(f"STAGE 1/2 incrop+snap | cube {min(k + 1, 20)}/20 | done {k} | eta_min {eta:.0f}\n")
    time.sleep(10)
if p.returncode != 0:
    (SN / "progress.txt").write_text(f"FAILED incrop+snap exited {p.returncode}\n")
    sys.exit(1)
(SN / "progress.txt").write_text("STAGE 2/2 scoring | cube 20/20 | done 20 | eta_min 1\n")


def load_npz(f):
    with np.load(f) as z:
        v = np.zeros((SIDE,) * 3, np.float32)
        if "values" in z.files:
            m = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
            v[m] = z["values"]
    return v


def auc(pos, neg):
    if len(pos) < 20 or len(neg) < 20:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


T = np.arange(-4, 5)
res = {"base": {"bm": [], "lab": [], "dist": [], "cube": []}, "snap": {"bm": [], "lab": [], "dist": [], "cube": []}}
for ci, o in zip(pick, sel):
    idx = np.where(owner == ci)[0]
    o_ = np.array(o)
    vols = {"base": np.load(FULL / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32),
            "snap": load_npz(out / "cubes" / "cube_{}_{}_{}.npz".format(*o))}
    loc = zyx[idx] - o_
    line = (centre[idx] - o_)[:, None, :] + T[None, :, None] * normal[idx][:, None, :]
    for k, v in vols.items():
        bm = ndimage.map_coordinates(v, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2]).max(1)
        prof = ndimage.map_coordinates(v, line.reshape(-1, 3).T, order=0, mode="constant").reshape(len(idx), len(T)) > 0
        d = np.where(prof, np.abs(T)[None, :], 99).min(1)
        res[k]["bm"].append(bm); res[k]["lab"].append(ink[idx]); res[k]["dist"].append(d); res[k]["cube"] += [ci] * len(idx)
rows = ["# Snap-to-layer test, 20 PHerc0841 cubes with the most test points (2026-12-16)", "",
        "Same cubes, same points, same scroll centre, same scorer (PR #2877 band max). base = plain incrop from the full run.", "",
        "| Version | Points | Ink AUC (pooled) | Per-cube mean | On sheet (0 vox) | 1 vox off | 2-4 off | Missed |",
        "|---|---|---|---|---|---|---|---|"]
summary = {}
for k, r in res.items():
    bm, lab, d, cu = (np.concatenate(r["bm"]), np.concatenate(r["lab"]), np.concatenate(r["dist"]), np.array(r["cube"]))
    per = [auc(bm[(cu == c) & lab], bm[(cu == c) & ~lab]) for c in pick]
    per = [x for x in per if x == x]
    summary[k] = dict(points=int(len(bm)), auc=round(auc(bm[lab], bm[~lab]), 4), per_cube=round(float(np.mean(per)), 4),
                      on=round(float(np.mean(d == 0)), 3), one=round(float(np.mean(d == 1)), 3),
                      off=round(float(np.mean((d >= 2) & (d <= 4))), 3), missed=round(float(np.mean(d == 99)), 3),
                      per_cube_list=[round(x, 4) for x in per])
    s = summary[k]
    rows.append(f"| {k} | {s['points']} | {s['auc']} | {s['per_cube']} | {s['on']:.0%} | {s['one']:.0%} | {s['off']:.0%} | {s['missed']:.0%} |")
b, s = summary["base"]["per_cube_list"], summary["snap"]["per_cube_list"]
if len(b) == len(s):
    rows.append(f"\nCubes where snap scored higher: {sum(x > y for x, y in zip(s, b))} of {len(b)}")
(SN / "snap_results.md").write_text("\n".join(rows) + "\n")
(SN / "snap_scores.json").write_text(json.dumps(summary, indent=1))
(SN / "progress.txt").write_text("DONE\n")
print("\n".join(rows))
