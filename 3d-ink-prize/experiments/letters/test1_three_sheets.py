#!/usr/bin/env python3
"""Test 1 (cause check, REVIEW-2026-12-18.md section 2A): the SAME argus-v3 read as runs/blur/phase0_read.py
(SCALE 1.18, robust MAD norm, 17 layers along the normal, h-flip TTA, Hann 384 windows) on three sheets:
  PHerc0841 seg 213127 (points.npz seg 0), PHerc0841 seg 022814 (seg 2, the kappa), PHerc0139 w047 window
  (native 9.362 um surface volume chunks fetched for one window only; label = the 2.399 um teacher map resized).
Writes runs/letters/test1_<name>.png (label | read, 2/98 percentile stretch) and test1_results.md."""
import os
import sys
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import tifffile
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
OUT = ROOT / "runs/letters"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repos/vesuvius-3d-recto-stos/src"))
from verify_z_bounds import check  # noqa: E402
from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader, robust_mad_normalize_slab  # noqa: E402
import zarr  # noqa: E402

UP, P, dev = 5, 384, torch.device("mps")
SCALE = 1.18
READER = load_whitelisted_25d_reader(str(ROOT / "weights/readers/argus-v3.pth"), device=dev)[0].eval()


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.inference_mode()
def read(stack, valid):
    H0, W0 = valid.shape
    sz = (int(round(W0 * SCALE)), int(round(H0 * SCALE)))
    st = np.stack([cv2.resize(l, sz, interpolation=cv2.INTER_LINEAR) for l in stack])
    va = cv2.resize(valid.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    return cv2.resize(read1(st, va), (W0, H0), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def read1(stack, valid):
    _, H, W = stack.shape
    out, wsum = np.zeros((H, W)), np.zeros((H, W))
    han = np.hanning(P + 2)[1:-1]
    win = np.clip(np.outer(han, han), 1e-3, None)
    starts = lambda n: [0] if n <= P else sorted({*range(0, n - P, 192), n - P})
    for a in starts(H):
        for b in starts(W):
            s = stack[:, a:a + P, b:b + P]; v = valid[a:a + P, b:b + P]
            if not v.any():
                continue
            h, w = v.shape
            x = np.zeros((17, P, P), np.float32); x[:, :h, :w] = robust_mad_normalize_slab(s, v)
            t = torch.from_numpy(x)[None, None].to(dev)
            lo = READER(t); lo = lo["ink"] if isinstance(lo, dict) else lo
            lf = READER(torch.flip(t, dims=(-1,))); lf = lf["ink"] if isinstance(lf, dict) else lf
            p = torch.sigmoid(0.5 * (lo[0, 0] + torch.flip(lf[0, 0], dims=(-1,)))).float().cpu().numpy()[:h, :w]
            out[a:a + h, b:b + w] += p * win[:h, :w] * v
            wsum[a:a + h, b:b + w] += win[:h, :w] * v
    return np.where(wsum > 0, out / np.maximum(wsum, 1e-9), 0)


def panel(name, img, valid, is_label):
    lo_, hi_ = (0, 1) if is_label else np.percentile(img[valid], [2, 98])
    x = (np.clip((img - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)
    bar = np.full((40, x.shape[1]), 40, np.uint8)
    cv2.putText(bar, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    return np.pad(np.vstack([bar, x]), ((0, 0), (0, 8)), constant_values=128)


rows = ["# Test 1: same argus-v3 read (SCALE 1.18) on three sheets", "",
        "| Sheet | Label | Pixels/points | AUC |", "|---|---|---|---|"]

# ---------- PHerc0841 traced sheets (exact phase0_read.py sampling, CT sampled on CPU so seg 0 fits) ----------
VOL_ID = "20250821151531"
pts = np.load(ROOT / "runs/2026-12-16-5cube/points.npz")
zyx_all, ink, seg, rc = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"], pts["rc"]
vol = zarr.open_array(str(ROOT / "data/p0841_full.zarr/0"), mode="r")
for s, tag in ((2, "0841_022814_kappa"), (0, "0841_213127")):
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
    lo_b = np.floor(np.nanmin(zyx_all[m].reshape(-1, 3), 0)).astype(int) - 10
    hi_b = np.ceil(np.nanmax(zyx_all[m].reshape(-1, 3), 0)).astype(int) + 10
    check(f"PHerc0841_{VOL_ID}", int(lo_b[0]), int(hi_b[0]))
    ct = torch.from_numpy(np.asarray(vol[lo_b[0]:hi_b[0], lo_b[1]:hi_b[1], lo_b[2]:hi_b[2]], dtype=np.float32))
    ctg = ct[None, None]
    shape = torch.tensor(ct.shape[::-1], dtype=torch.float32)

    def sample(p):
        q = torch.from_numpy(p - lo_b).float().flip(-1)
        g = (2 * q / (shape - 1) - 1)[None, None]
        outp = np.empty(p.shape[:2], np.float32)
        for a in range(0, p.shape[0], 512):
            outp[a:a + 512] = F.grid_sample(ctg, g[:, :, a:a + 512], mode="bilinear", align_corners=True)[0, 0, 0].numpy()
        return outp

    stack = np.stack([sample(cen_u - L * nrm_u).round() * valid for L in range(-8, 9)]).astype(np.float32)
    del ct, ctg
    prob = read(stack, valid)
    v = prob[r * UP, c * UP]
    lab = ink[m]
    a = auc(v[lab], v[~lab])
    rows.append(f"| PHerc0841 {tag} (seg {s}) | human (PR #2877) | {int(m.sum())} points | {a:.3f} |")
    print(rows[-1], flush=True)
    lab_img = np.zeros((H, W), np.float32); lab_img[r, c] = lab
    lab_img = cv2.resize(lab_img, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
    np.save(OUT / f"test1_{tag}_prob.npy", prob.astype(np.float16))
    cv2.imwrite(str(OUT / f"test1_{tag}.png"),
                np.hstack([panel("human ink label", lab_img, valid, True), panel(f"argus-v3 read AUC {a:.3f}", prob, valid, False)]))

# ---------- PHerc0139 w047: one window of the native 9.362 um surface volume ----------
SEGP = "PHerc0139/segments/20260206000001-w047_2026020613"
BASE = f"https://vesuvius-challenge-open-data.s3.amazonaws.com/{SEGP}/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/0"
CH, CW = 5840, 8440
check("PHerc0139", 0, 28)  # PHerc0139 is not a GP scroll; surface-volume layers, not volume z
lab_full = tifffile.imread(OUT / "w047_dl/label2399.tif")
lab9 = cv2.resize(lab_full, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
del lab_full
WH, WW = 640, 1280
best, bw = -1, None
for a in range(0, CH - WH, 128):
    for b in range(0, CW - WW, 128):
        L = lab9[a:a + WH, b:b + WW]
        cov = (L > 0).mean()
        f = (L > 0.5).mean()
        sc = f * (1 - f) if cov > 0.97 else -1
        if sc > best:
            best, bw = sc, (a, b)
a0, b0 = bw
a0, b0 = (a0 // 128) * 128, (b0 // 128) * 128
sv = np.zeros((28, WH, WW), np.uint8)
for cy in range(a0 // 128, (a0 + WH) // 128):
    for cx in range(b0 // 128, (b0 + WW) // 128):
        raw = urllib.request.urlopen(f"{BASE}/0/{cy}/{cx}", timeout=60).read()
        sv[:, cy * 128 - a0:(cy + 1) * 128 - a0, cx * 128 - b0:(cx + 1) * 128 - b0] = np.frombuffer(raw, np.uint8).reshape(28, 128, 128)
np.save(OUT / "w047_dl/window_sv.npy", sv)
lab = lab9[a0:a0 + WH, b0:b0 + WW]
valid = sv.mean(0) > 0
res = {}
for order, stk in (("fwd", sv[6:23]), ("rev", sv[6:23][::-1])):
    prob = read(stk.astype(np.float32), valid)
    sel = valid & ((lab > 0.5) | (lab < 0.2))
    res[order] = (auc(prob[sel & (lab > 0.5)], prob[sel & (lab < 0.2)]), prob)
order = max(res, key=lambda k: res[k][0])
a, prob = res[order]
rows.append(f"| PHerc0139 w047 window y{a0} x{b0} {WH}x{WW} (layers 6-22, {order}; other order "
            f"{res['rev' if order == 'fwd' else 'fwd'][0]:.3f}) | teacher map (model-made, resized 2.399->9.36 um) | "
            f"{int(valid.sum())} px | {a:.3f} |")
print(rows[-1], flush=True)
np.save(OUT / "test1_0139_w047_prob.npy", prob.astype(np.float16))
cv2.imwrite(str(OUT / "test1_0139_w047.png"),
            np.hstack([panel("teacher label (model-made)", lab, valid, True), panel(f"argus-v3 read AUC {a:.3f}", prob, valid, False)]))
rows += ["", "w047 (20260206000001) is NOT in data/train/reader-v2-labels/manifest.csv; same-date neighbours w042 "
         "(20260206000000) and w054 (20260206000002) ARE, so it is a same-scroll different-wrap holdout for argus-v3."]
(OUT / "test1_results.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
