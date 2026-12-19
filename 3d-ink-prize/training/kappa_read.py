"""Morning eval for the thin-target retrain (12/18): phase0_read.py logic (hand-traced PHerc0841 kappa sheet, seg 2,
SCALE 1.18, h-flip TTA, AUC at the traced points), reader = argus-v3 architecture with each snapshot's weights.
Usage: .venv/bin/python train_thin/kappa_read.py [base] [train_thin/ckpt/snap_01000.pt ...]   (no args = base + all snaps + last)
Writes train_thin/kappa/seg2_<tag>.png and appends AUC rows to train_thin/kappa/kappa_results.md. Run AFTER training (uses MPS)."""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"
OUT = ROOT / "train_thin/kappa"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repos/vesuvius-3d-recto-stos/src"))
from verify_z_bounds import check  # noqa: E402
from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader, robust_mad_normalize_slab  # noqa: E402
import zarr  # noqa: E402

UP, P, dev = 5, 384, torch.device("mps")
VOL_ID = "20250821151531"
import os
SCALE = float(os.environ.get("SCALE", "1.18"))  # in-plane zoom before reading (1.18 = 9.37 um shown at ~7.9 um size)
BASE = load_whitelisted_25d_reader(str(ROOT / "weights/readers/argus-v3.pth"), device=dev)[0].eval()
READERS = [BASE]
import glob as _g
CK = sys.argv[1:] or (["base"] + sorted(_g.glob(str(ROOT / "train_thin/ckpt/snap_*.pt"))) + [str(ROOT / "train_thin/ckpt/last.pt")])
BASE_SD = {k: v.clone() for k, v in BASE.state_dict().items()}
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


OUT.mkdir(parents=True, exist_ok=True)
rows = []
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

    stack = np.stack([sample(cen_u - L * nrm_u).round() * valid for L in range(-8, 9)]).astype(np.float32)  # sign -1 as phase0
    lab = ink[m]
    lab_img = np.zeros((H, W), np.float32); lab_img[r, c] = lab
    lab_img = cv2.resize(lab_img, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
    for ck in CK:
        if ck == "base":
            BASE.load_state_dict(BASE_SD); TAG = "base_argus-v3"
        else:
            if not os.path.exists(ck): continue
            BASE.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True); TAG = Path(ck).stem
        BASE.to(dev).eval()
        prob = read(stack, valid)
        v = prob[r * UP, c * UP]
        a = auc(v[lab], v[~lab])
        panels = []
        for name, img in [("human ink label", lab_img), (f"{TAG} AUC {a:.3f}", prob)]:
            lo_, hi_ = (0, 1) if name.startswith("human") else np.percentile(img[valid], [2, 98])
            x = (np.clip((img - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * 255).astype(np.uint8)
            bar = np.full((40, x.shape[1]), 40, np.uint8)
            cv2.putText(bar, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
            panels.append(np.pad(np.vstack([bar, x]), ((0, 0), (0, 8)), constant_values=128))
        cv2.imwrite(str(OUT / f"seg{s}_{TAG}.png"), np.hstack(panels))
        row = f"| {TAG} | {s} | {int(m.sum())} | {a:.4f} |"; rows.append(row); print(row, flush=True)
        f = OUT / "kappa_results.md"
        if not f.exists(): f.write_text("# Thin retrain: kappa hand-traced sheet (SCALE 1.18)\n\n| Weights | Sheet | Points | AUC |\n|---|---|---|---|\n")
        with open(f, "a") as fh: fh.write(row + "\n")
