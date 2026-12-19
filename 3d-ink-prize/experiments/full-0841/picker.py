#!/usr/bin/env python3
"""Picker test on the saved full-0841 predictions (no model runs).

Question: inside one crop, using only the two methods' own outputs (no labels, nothing outside the crop),
can we tell which method read the right sheet, or combine them better than either alone?

Rules are fixed BEFORE scoring (no tuning on labels):
  incrop / recto       each method alone (baselines)
  mean                 plain average (the 0.72 result)
  rank_mean            each method's values turned into percentiles within the crop, then averaged
                       (fixes the two methods using different probability scales)
  pick_confident       per crop, keep the method whose top 1% of values is higher (more sure of its ink)
  pick_contrast        per crop, keep the method with the wider spread of values on its sheets
  oracle               per crop, the better method by the labels (NOT allowed; shows the ceiling only)
Scored exactly like run_full.py: PR #2877 points, band max -4..+4, Hann blending of overlapping crops,
plus per-crop AUC on points owned by that crop.
"""
import json, sys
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
NPT = len(zyx)


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pct(vol, v):
    """Percentile of point values v within the crop's nonzero (on-sheet) voxels."""
    nz = np.sort(vol[vol > 0].ravel())
    if nz.size == 0:
        return np.zeros_like(v)
    return np.searchsorted(nz, v, side="right") / nz.size * (v > 0)


def feats(vol):
    nz = vol[vol > 0]
    if nz.size < 100:
        return {"top1": 0.0, "std": 0.0}
    return {"top1": float(np.mean(np.sort(nz)[-max(1, nz.size // 100):])), "std": float(nz.std())}


RULES = ["incrop", "recto", "mean", "rank_mean", "pick_confident", "pick_contrast", "oracle"]
cache = RUN / "picker_samples.npz"
if not cache.exists():
    rec = []  # per crop: idx, w, v_inc, v_rec, p_inc, p_rec, feats
    for ci, o in enumerate(origins):
        o_ = np.array(o)
        inside = np.all((zyx >= o_) & (zyx <= o_ + SIDE - 1), axis=(1, 2))
        if not inside.any():
            continue
        vi = np.load(RUN / "probs/incrop" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32)
        vr = np.load(RUN / "probs/recto" / ("z{}_y{}_x{}.npy".format(*o))).astype(np.float32)
        loc = zyx[inside] - o_
        c = loc.reshape(-1, 3).T
        a = ndimage.map_coordinates(vi, c, order=1, mode="nearest").reshape(loc.shape[:2])
        b = ndimage.map_coordinates(vr, c, order=1, mode="nearest").reshape(loc.shape[:2])
        w = (np.sin(np.pi * (centre[inside] - o_ + 0.5) / SIDE) ** 2).prod(-1)
        fi, fr = feats(vi), feats(vr)
        rec.append(dict(ci=ci, idx=np.where(inside)[0], w=w, a=a, b=b, pa=pct(vi, a), pb=pct(vr, b),
                        fi=[fi["top1"], fi["std"]], fr=[fr["top1"], fr["std"]]))
        print(f"crop {ci + 1}/{len(origins)}", flush=True)
    np.savez(cache, recs=np.array(rec, dtype=object), allow_pickle=True)
recs = list(np.load(cache, allow_pickle=True)["recs"])

# per-crop label AUC of each method alone (only for the oracle ceiling)
owner = np.full(NPT, -1); best_w = np.full(NPT, -1.0)
for r in recs:
    better = r["w"] > best_w[r["idx"]]
    best_w[r["idx"][better]] = r["w"][better]; owner[r["idx"][better]] = r["ci"]


def crop_auc(r, vals):
    m = owner[r["idx"]] == r["ci"]
    lab = ink[r["idx"]][m]
    if lab.sum() < 20 or (~lab).sum() < 20:
        return None
    bm = vals[m].max(1)
    return auc(bm[lab], bm[~lab])


out, choice_log = {}, []
for rule in RULES:
    wsum = np.zeros(NPT); vsum = np.zeros((NPT, 9)); per = []
    for r in recs:
        if rule == "incrop": v = r["a"]
        elif rule == "recto": v = r["b"]
        elif rule == "mean": v = (r["a"] + r["b"]) / 2
        elif rule == "rank_mean": v = (r["pa"] + r["pb"]) / 2
        elif rule == "pick_confident": v = r["a"] if r["fi"][0] >= r["fr"][0] else r["b"]
        elif rule == "pick_contrast": v = r["a"] if r["fi"][1] >= r["fr"][1] else r["b"]
        else:  # oracle: better per-crop label AUC (ceiling only, not allowed)
            ai, ar = crop_auc(r, r["a"]), crop_auc(r, r["b"])
            v = r["b"] if (ai is not None and ar is not None and ar > ai) else r["a"]
        # put both methods on one scale when the rule mixes them across crops
        if rule in ("pick_confident", "pick_contrast", "oracle"):
            v = r["pa"] if v is r["a"] else r["pb"]
        wsum[r["idx"]] += r["w"]; vsum[r["idx"]] += r["w"][:, None] * v
        a_ = crop_auc(r, v)
        if a_ is not None:
            per.append(a_)
        if rule in ("pick_confident", "pick_contrast"):
            choice_log.append((rule, r["ci"], "incrop" if (r["pa"] is v) else "recto"))
    cov = wsum > 0
    bl = (vsum[cov] / wsum[cov][:, None]).max(1)
    lab = ink[cov]
    out[rule] = {"blended_auc": round(auc(bl[lab], bl[~lab]), 4), "per_crop_mean": round(float(np.mean(per)), 4),
                 "per_crop_min": round(float(np.min(per)), 4), "crops_below_0.5": int(np.sum(np.array(per) < 0.5)),
                 "n_crops": len(per)}
    print(rule, out[rule], flush=True)

picks = {}
for rule, ci, m in choice_log:
    picks.setdefault(rule, {"incrop": 0, "recto": 0})[m] += 1
out["_picks"] = picks
(RUN / "picker_scores.json").write_text(json.dumps(out, indent=1))
lines = ["# Picker test on saved full-0841 predictions (2026-12-16)", "",
         "Rules fixed before scoring; same scorer as the full run (PR #2877 points, band max, Hann blending).", "",
         "| Rule | Blended AUC | Per-crop mean | Worst crop | Crops < 0.5 |", "|---|---|---|---|---|"]
for k in RULES:
    r = out[k]
    lines.append(f"| {k} | {r['blended_auc']} | {r['per_crop_mean']} | {r['per_crop_min']} | {r['crops_below_0.5']} of {r['n_crops']} |")
lines += ["", f"Picks per rule (all crops): {json.dumps(picks)}", "oracle uses the labels: a ceiling, not a method."]
(RUN / "picker_results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
