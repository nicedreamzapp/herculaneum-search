#!/usr/bin/env python3
"""Render PHerc0841 seg 213127 at 1 voxel/px along the traced mesh (x5 upsampled, band max -4..+4, Hann blend) from
the frozen 219 cubes (runs/full-0841/probs/incrop_m7avg35argus118) PLUS the new strip cubes (runs/letters/strip/out_*).
Writes strip_seg<N>.png (human label | read, 2/98 stretch), strip_seg<N>_showcase.png (CLAHE-style local stretch like
recto's 4th panel), and AUC on all points / on points newly covered."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, cv2
from scipy import ndimage
from scipy.stats import rankdata

ROOT = Path.home() / "vesuvius-3d-ink"; D = ROOT / "runs/letters/strip"
sys.path.insert(0, str(ROOT / "runs/full-0841"))
import run_full as rf  # noqa: E402
UP = 5
s = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def load_npz(f):
    with np.load(f) as z:
        v = np.zeros((256,) * 3, np.float16)
        if "values" in z.files:
            m = np.unpackbits(z["mask_bits"]).astype(bool).reshape(256, 256, 256); v[m] = z["values"]
    return v


cubes = [(np.array(o), ROOT / "runs/full-0841/probs/incrop_m7avg35argus118" / f"{rf.cname(o)}.npy", "old") for o in rf.origins()]
for ph in ("A", "B"):
    of = D / f"origins_{ph}.json"
    for o in json.loads(of.read_text()):
        f = D / f"out_{ph}/cubes" / "cube_{}_{}_{}.npz".format(*o)
        if f.exists():
            cubes.append((np.array(o), f, "new"))
print(sum(c[2] == "new" for c in cubes), "new cubes on disk", flush=True)

p = np.load(ROOT / "runs/2026-12-16-5cube/points.npz")
zyx_all, ink, seg, rc = p["zyx"].astype(np.float64), p["ink"].astype(bool), p["seg"], p["rc"]
m = seg == s
r, c = rc[m, 0] - rc[m, 0].min(), rc[m, 1] - rc[m, 1].min()
H, W = r.max() + 1, c.max() + 1
grid = np.full((H, W, 9, 3), np.nan); grid[r, c] = zyx_all[m]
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
P = cen_u[valid]; N = nrm_u[valid]
band = np.stack([P + L * N for L in range(-4, 5)], 1)
wsum, vsum, wold = np.zeros(len(P)), np.zeros((len(P), 9)), np.zeros(len(P))
for o, f, kind in cubes:
    inside = np.all((band >= o) & (band <= o + 255), axis=(1, 2))
    if not inside.any():
        continue
    vol = (np.load(f) if kind == "old" else load_npz(f)).astype(np.float32)
    loc = band[inside] - o
    v = ndimage.map_coordinates(vol, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2])
    w = rf.hann(P[inside] - o); idx = np.where(inside)[0]
    wsum[idx] += w; vsum[idx] += w[:, None] * v
    if kind == "old":
        wold[idx] += w
prob = np.full(size, np.nan, np.float32); oldcov = np.zeros(size, bool)
cov = wsum > 0
pv = np.full(len(P), np.nan); pv[cov] = (vsum[cov] / wsum[cov][:, None]).max(1)
prob[valid] = pv; oc = np.zeros(len(P), bool); oc[:] = wold > 0; oldcov[valid] = oc
np.save(D / f"strip_seg{s}_prob.npy", prob.astype(np.float16))


def auc(a, b):
    rr = rankdata(np.concatenate([a, b])); return float((rr[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


vp = prob[r * UP, c * UP]; lab = ink[m]; ok = np.isfinite(vp); newp = ok & ~oldcov[r * UP, c * UP]
lines = [f"seg {s}: covered {ok.mean():.1%} of {m.sum()} points",
         f"AUC all covered {auc(vp[ok & lab], vp[ok & ~lab]):.3f}",
         f"AUC newly covered only ({newp.sum()} pts) {auc(vp[newp & lab], vp[newp & ~lab]):.3f}" if (newp & lab).any() else "no new ink points"]
print("\n".join(lines)); (D / f"strip_seg{s}_auc.txt").write_text("\n".join(lines) + "\n")
okp = np.isfinite(prob)
lab_img = np.zeros((H, W), np.float32); lab_img[r, c] = lab
lab_img = cv2.resize(lab_img, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
lo, hi = np.percentile(prob[okp], [2, 98])
lin = np.where(okp, np.clip((np.nan_to_num(prob) - lo) / max(hi - lo, 1e-6), 0, 1), 0.25)
u8 = (np.clip((np.nan_to_num(prob) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
loc = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32) / 255
loc = np.where(okp, loc, 0.25)


def pan(name, img):
    x = (img * 255).astype(np.uint8); bar = np.full((40, x.shape[1]), 40, np.uint8)
    cv2.putText(bar, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    return np.pad(np.vstack([bar, x]), ((0, 0), (0, 8)), constant_values=128)


cv2.imwrite(str(D / f"strip_seg{s}.png"), np.hstack([pan("human ink label", lab_img), pan("frozen pipeline, 1 vox/px", lin)]))
cv2.imwrite(str(D / f"strip_seg{s}_showcase.png"), np.hstack([pan("human ink label", lab_img), pan("2/98 stretch", lin), pan("local contrast stretch", loc)]))
