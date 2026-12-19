"""AUC on seg 0 (213127) restricted to points whose local CT (data/p0841_full.zarr) is non-zero at the point."""
import sys; from pathlib import Path; import numpy as np, zarr
from scipy.stats import rankdata
ROOT = Path.home() / "vesuvius-3d-ink"; sys.path.insert(0, str(ROOT))
from verify_z_bounds import check
p = np.load(ROOT / "runs/2026-12-16-5cube/points.npz"); m = p["seg"] == 0
zyx = p["zyx"][m][:, 4].astype(np.float64); ink = p["ink"][m].astype(bool); rc = p["rc"][m]
r, c = rc[:, 0] - rc[:, 0].min(), rc[:, 1] - rc[:, 1].min()
lo = np.floor(np.nanmin(zyx, 0)).astype(int); hi = np.ceil(np.nanmax(zyx, 0)).astype(int) + 1
check("PHerc0841_20250821151531", int(lo[0]), int(hi[0]))
vol = zarr.open_array(str(ROOT / "data/p0841_full.zarr/0"), mode="r")
ct = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
q = np.round(np.nan_to_num(zyx) - lo).astype(int); q = np.clip(q, 0, np.array(ct.shape) - 1)
has = ct[q[:, 0], q[:, 1], q[:, 2]] > 0
prob = np.load(ROOT / "runs/letters/test1_0841_213127_prob.npy").astype(np.float32); v = prob[r * 5, c * 5]
def auc(a, b):
    rr = rankdata(np.concatenate([a, b])); return float((rr[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
print(f"CT present at {has.mean():.1%} of {m.sum()} points; ink points with CT {int((has & ink).sum())}")
print(f"AUC all {auc(v[ink], v[~ink]):.3f}; AUC CT-present only {auc(v[ink & has], v[~ink & has]):.3f}")
