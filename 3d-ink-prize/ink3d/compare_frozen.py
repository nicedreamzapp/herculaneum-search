#!/usr/bin/env python3
"""Compare ink3d per-crop outputs with the frozen research outputs (runs/m7/out_avg35argus118/cubes).
usage: compare_frozen.py <ink3d out folder> <origin z,y,x> [<origin> ...]"""
import sys
from pathlib import Path
import numpy as np

SIDE = 256
FROZEN = Path.home() / "vesuvius-3d-ink/runs/m7/out_avg35argus118/cubes"


def load(f):  # same as load_npz in runs/m7/run_snap.py, plus the mask
    with np.load(f) as z:
        v = np.zeros((SIDE,) * 3, np.float32)
        m = np.zeros((SIDE,) * 3, bool)
        if "values" in z.files:
            m = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
            v[m] = z["values"]
        return v, m, int(z["sheets"])


out = Path(sys.argv[1])
for o in sys.argv[2:]:
    name = "cube_{}_{}_{}.npz".format(*o.split(","))
    a, ma, sa = load(out / "crops" / name)
    b, mb, sb = load(FROZEN / name)
    both = ma & mb
    print(f"{name}: sheets new {sa} frozen {sb} | ink voxels new {ma.sum()} frozen {mb.sum()} shared {both.sum()} | "
          f"max abs diff (whole cube) {np.abs(a - b).max():.3g} | corr (whole cube) {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.6f} | "
          f"corr (shared ink voxels) {np.corrcoef(a[both], b[both])[0, 1]:.6f}")
