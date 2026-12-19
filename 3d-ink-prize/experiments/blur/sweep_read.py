#!/usr/bin/env python3
"""Blur diagnosis: run the argus-v3 reader on the HAND-TRACED sheet (PR #2877 mesh points, upsampled from their
5.1-voxel grid to 1 voxel/pixel), no surface model involved. If letters come out sharp here, our blur comes from our
own sheets; if not, the reader itself is the limit. Diagnosis only (legal lower-region PHerc0841 points).
Writes runs/blur/seg<N>.png (label | traced read, both directions) and blur_results.md."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
OUT = ROOT / "runs/blur"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repos/vesuvius-3d-recto-stos/src"))
from verify_z_bounds import check  # noqa: E402
from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader, robust_mad_normalize_slab  # noqa: E402
import zarr  # noqa: E402

UP, P, dev = 5, 384, torch.device("mps")
VOL_ID = "20250821151531"
import os
SCALE = float(os.environ.get("SCALE", "1.0"))  # in-plane zoom before reading (1.18 = 9.37 um shown at ~7.9 um size)
NAMES = os.environ.get("READERS", "argus-v3").split(",")
TAG = os.environ.get("TAG", "base")
STEP = float(os.environ.get("STEP", "1.0"))  # spacing between the 17 layers, in voxels
OFFSETS = [float(x) for x in os.environ.get("OFFSETS", "0").split(",")]  # depth shifts averaged
READERS = [load_whitelisted_25d_reader(str(ROOT / f"weights/readers/{n}.pth"), device=dev)[0].eval() for n in NAMES]
pts = np.load(ROOT / "runs/2026-12-16-5cube/points.npz")
zyx_all, ink, seg, rc = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"], pts["rc"]
vol = zarr.open_array(str(ROOT / "data/p0841_full.zarr/0"), mode="r")


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.inference_mode()
def read(stack, valid):
    if SCALE != 1.0:
        H0, W0 = valid.shape
        sz = (int(round(W0 * SCALE)), int(round(H0 * SCALE)))
        st = np.stack([cv2.resize(l, sz, interpolation=cv2.INTER_LINEAR) for l in stack])
        va = cv2.resize(valid.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
        return cv2.resize(read1(st, va), (W0, H0), interpolation=cv2.INTER_AREA)
    return read1(stack, valid)


@torch.inference_mode()
def read1(stack, valid):
    """stack (17, H, W) float, valid (H, W) bool -> sigmoid ink (H, W), Hann-blended 384 windows, h-flip TTA."""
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
            p = 0
            for reader in READERS:
                lo = reader(t); lo = lo["ink"] if isinstance(lo, dict) else lo
                lf = reader(torch.flip(t, dims=(-1,))); lf = lf["ink"] if isinstance(lf, dict) else lf
                p = p + torch.sigmoid(0.5 * (lo[0, 0] + torch.flip(lf[0, 0], dims=(-1,)))).float().cpu().numpy()[:h, :w]
            p = p / len(READERS)
            out[a:a + h, b:b + w] += p * win[:h, :w] * v
            wsum[a:a + h, b:b + w] += win[:h, :w] * v
    return np.where(wsum > 0, out / np.maximum(wsum, 1e-9), 0)


rows = ["# Reader on the hand-traced sheet (blur diagnosis)", "",
        "| Sheet | Points | AUC |", "|---|---|---|"]
for s in (2,):
    m = seg == s
    r, c = rc[m, 0] - rc[m, 0].min(), rc[m, 1] - rc[m, 1].min()
    H, W = r.max() + 1, c.max() + 1
    grid = np.full((H, W, 9, 3), np.nan)
    grid[r, c] = zyx_all[m]
    known = ~np.isnan(grid[..., 4, 0])
    # upsample centre and +1 points to 1 voxel / pixel (bilinear over the traced grid, holes stay holes)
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
    ctg = ct[None, None].to(dev)
    shape = torch.tensor(ct.shape[::-1], dtype=torch.float32, device=dev)  # x, y, z sizes for grid_sample

    def sample(p):  # p (H, W, 3) zyx absolute -> trilinear CT
        q = torch.from_numpy(p - lo_b).float().to(dev).flip(-1)  # -> xyz local
        g = (2 * q / (shape - 1) - 1)[None, None]
        return F.grid_sample(ctg, g, mode="bilinear", align_corners=True)[0, 0, 0].cpu().numpy()

    res, imgs = {}, []
    for sign, name in ((-1, TAG),):
        prob = 0
        for o in OFFSETS:
            stack = np.stack([sample(cen_u + sign * (L * STEP + o) * nrm_u).round() * valid for L in range(-8, 9)]).astype(np.float32)
            prob = prob + read(stack, valid) / len(OFFSETS)
        # score at the original traced points, band max -4..+4 like the main scorer is not possible on a 2D read,
        # so score the read at each point's own pixel
        v = prob[r * UP, c * UP] if True else None
        lab = ink[m]
        res[name] = auc(v[lab], v[~lab])
        imgs.append((name, prob))
    rows.append(f"| {s} | {int(m.sum())} | {res[TAG]:.3f} |")
    lab_img = np.zeros((H, W), np.float32); lab_img[r, c] = ink[m]
    lab_img = cv2.resize(lab_img, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
    panels = []
    for name, img in [("human ink label", lab_img)] + imgs:
        lo_, hi_ = (0, 1) if name.startswith("human") else np.percentile(img[valid], [2, 98])
        x = (np.clip((img - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)
        bar = np.full((40, x.shape[1]), 40, np.uint8)
        cv2.putText(bar, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        panels.append(np.pad(np.vstack([bar, x]), ((0, 0), (0, 8)), constant_values=128))
    cv2.imwrite(str(OUT / "sweep" / f"seg{s}_{TAG}.png"), np.hstack(panels))
(OUT / "sweep" / f"res_{TAG}.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
