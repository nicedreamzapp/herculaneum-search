#!/usr/bin/env python3
"""THIN-RETRAIN COPY (12/18) of run_snap.py: reader weights from train_thin/ckpt, outputs tagged t<STEP> (never touches s<STEP> files).
m7 surface test: incrop with the organisers' m7 surface model, two modes (m7 band; mean of m7 and atlas bands),
both with atlas normals, on the SAME 20 PHerc0841 cubes as the snap test. Scored against plain incrop (base, from the
full run) and incrop+snap with the identical scorer, same points, same scroll centre.
Progress: runs/m7/progress.txt   Results: runs/m7/m7_results.md"""
import json, os, subprocess, sys, time
STEP = sys.argv[1]  # e.g. 03000 or last
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
M7 = ROOT / "runs/m7"
SN = ROOT / "runs/snap"
FULL = ROOT / "runs/full-0841"
sys.path.insert(0, str(ROOT))
from verify_z_bounds import check  # noqa: E402

SIDE, VOL_ID = 256, "20250821151531"
MODES = ("avg35argus118", f"avg35argus118t{STEP}")  # avg35 = cutoff 0.35 (saved); avg35argus = same sheets, argus-v3 reader
origins = [tuple(int(v) for v in o) for o in
           json.loads((ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json").read_text())]
pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
zyx, ink = pts["zyx"].astype(np.float64), pts["ink"].astype(bool)
centre = zyx[:, 4]
normal = zyx[:, 5] - zyx[:, 4]
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
owner = np.load(FULL / "sheet_check_points.npz")["owner"]
sel = [tuple(int(v) for v in o) for o in json.loads((SN / "origins_20.json").read_text())]
pick = [origins.index(o) for o in sel]  # same cubes, same order as the snap test
for o in sel:
    check(f"PHerc0841_{VOL_ID}", o[0], o[0] + SIDE)
N = len(sel)


def prog(s):
    (M7 / f"t{STEP}_progress.txt").write_text(s + "\n")


def _fail(t, e, tb):
    prog(f"FAILED {t.__name__}: {str(e)[:120]}")
    sys.__excepthook__(t, e, tb)


sys.excepthook = _fail


for si, mode in enumerate(MODES, 1):
    out = M7 / f"out_{mode}"
    cmd = [str(ROOT / ".venv/bin/python"), str(M7 / "incrop_m7.py"), "--volume", str(ROOT / "data/p0841_full.zarr"),
           "--volume-id", VOL_ID, "--voxel-um", "9.366", "--origins", str(SN / "origins_20.json"), "--out", str(out),
           "--device", "mps", "--villa", str(ROOT / "repos/villa"), "--umbilicus", str(SN / "umbilicus_full.json")]
    t0 = time.time()
    done0 = len(list((out / "cubes").glob("*.npz"))) if (out / "cubes").exists() else 0
    p = subprocess.Popen(cmd, stdout=open(M7 / f"{mode}.log", "a"), stderr=subprocess.STDOUT,
                         cwd=str(ROOT / "repos/incrop-3d-ink"), env={**os.environ, "M7_MODE": "avg", "BAND": "0.35", "READER": "argus", "SCALE": "1.18", **({"ARGUS_CKPT": str(ROOT / ("train_thin/ckpt/last.pt" if STEP == "last" else f"train_thin/ckpt/snap_{STEP}.pt"))} if mode == f"avg35argus118t{STEP}" else {})})
    while p.poll() is None:
        k = len(list((out / "cubes").glob("*.npz"))) if (out / "cubes").exists() else 0
        new = k - done0
        eta = (time.time() - t0) / new * (N - k) / 60 if new > 0 else -1
        prog(f"STAGE {si}/{len(MODES) + 1} incrop+m7 ({mode}) | cube {min(k + 1, N)}/{N} | done {k} | eta_min {eta:.0f}")
        time.sleep(10)
    if p.returncode != 0:
        prog(f"FAILED incrop+m7 ({mode}) exited {p.returncode}")
        sys.exit(1)
prog(f"STAGE {len(MODES) + 1}/{len(MODES) + 1} scoring | cube {N}/{N} | done {N} | eta_min 1")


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
names = ["base", "snap"] + [f"m7_{m}" for m in MODES]
res = {k: {"bm": [], "lab": [], "dist": [], "cube": []} for k in names}
for ci, o in zip(pick, sel):
    idx = np.where(owner == ci)[0]
    o_ = np.array(o)
    vols = {"base": np.load(FULL / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32),
            "snap": load_npz(SN / "snap_out/cubes" / "cube_{}_{}_{}.npz".format(*o))}
    for m in MODES:
        vols[f"m7_{m}"] = load_npz(M7 / f"out_{m}/cubes" / "cube_{}_{}_{}.npz".format(*o))
    loc = zyx[idx] - o_
    line = (centre[idx] - o_)[:, None, :] + T[None, :, None] * normal[idx][:, None, :]
    for k, v in vols.items():
        bm = ndimage.map_coordinates(v, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2]).max(1)
        prof = ndimage.map_coordinates(v, line.reshape(-1, 3).T, order=0, mode="constant").reshape(len(idx), len(T)) > 0
        d = np.where(prof, np.abs(T)[None, :], 99).min(1)
        res[k]["bm"].append(bm); res[k]["lab"].append(ink[idx]); res[k]["dist"].append(d); res[k]["cube"] += [ci] * len(idx)
rows = ["# scale test (argus-v3, sheets zoomed 1.18x before reading), 20 PHerc0841 cubes with the most test points (2026-12-16)", "",
        "Same cubes, points, scroll centre and scorer (PR #2877 band max) as the snap test. base = plain incrop from the "
        "full run; snap = incrop+snap; m7_m7 = m7 band + atlas normals; m7_avg = mean(m7, atlas) band + atlas normals.", "",
        "| Version | Points | Ink AUC (pooled) | Per-cube mean | On sheet (0 vox) | 1 vox off | 2-4 off | Missed |",
        "|---|---|---|---|---|---|---|---|"]
summary = {}
for k, r in res.items():
    bm, lab, d, cu = (np.concatenate(r["bm"]), np.concatenate(r["lab"]), np.concatenate(r["dist"]), np.array(r["cube"]))
    per = [auc(bm[(cu == c) & lab], bm[(cu == c) & ~lab]) for c in pick]
    keep = [x == x for x in per]
    summary[k] = dict(points=int(len(bm)), auc=round(auc(bm[lab], bm[~lab]), 4),
                      per_cube=round(float(np.mean([x for x in per if x == x])), 4),
                      on=round(float(np.mean(d == 0)), 3), one=round(float(np.mean(d == 1)), 3),
                      off=round(float(np.mean((d >= 2) & (d <= 4))), 3), missed=round(float(np.mean(d == 99)), 3),
                      per_cube_list=[round(x, 4) if x == x else None for x in per], valid=keep)
    s = summary[k]
    rows.append(f"| {k} | {s['points']} | {s['auc']} | {s['per_cube']} | {s['on']:.0%} | {s['one']:.0%} | {s['off']:.0%} | {s['missed']:.0%} |")
b = summary["base"]["per_cube_list"]
rows.append("")
for k in names[1:]:
    s = summary[k]["per_cube_list"]
    both = [(x, y) for x, y in zip(s, b) if x is not None and y is not None]
    rows.append(f"Cubes where {k} scored higher than base: {sum(x > y for x, y in both)} of {len(both)}")
(M7 / f"t{STEP}_results.md").write_text("\n".join(rows) + "\n")
(M7 / f"t{STEP}_scores.json").write_text(json.dumps(summary, indent=1))
prog("DONE")
print("\n".join(rows))
