#!/usr/bin/env python3
"""Strip prep: pick the minimal set of NEW 256^3 cubes (128-lattice, same as the frozen origins) whose central
128^3 holds PHerc0841 seg 213127 traced points, split into phase A (sheet rows 0-169: the mu and tau-epsilon lines)
and phase B (rows 170+), then build data/p0841_letters.zarr: a NEW sibling zarr whose chunks are hard links to the
existing data/p0841_full.zarr chunks where present, else downloaded from open data. Existing zarr is never written."""
import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path.home() / "vesuvius-3d-ink"; sys.path.insert(0, str(ROOT))
from verify_z_bounds import check
VOL = "PHerc0841_20250821151531"
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"
OLD, NEW, OUT = ROOT / "data/p0841_full.zarr", ROOT / "data/p0841_letters.zarr", ROOT / "runs/letters/strip"
ex = set(map(tuple, json.load(open(ROOT / "repos/incrop-3d-ink/benchmark/origins_PHerc0841.json"))))
p = np.load(ROOT / "runs/2026-12-16-5cube/points.npz")
segs = [int(a) for a in (sys.argv[1:] or ["0"])]
phases = {"A": [], "B": []}
for s in segs:
    m = (p["seg"] == s) & ~np.isnan(p["zyx"][:, 4]).any(1)
    pts = p["zyx"][m][:, 4]; r = p["rc"][m, 0] - p["rc"][p["seg"] == s, 0].min()
    cen = np.floor((pts - 64) / 128).astype(int) * 128
    for ph, b in (("A", r < 170), ("B", r >= 170)):
        for c in sorted(set(map(tuple, cen[b].tolist())) - ex):
            if c not in phases["A"] and c not in phases[ph]:
                phases[ph].append(c)
for ph, os_ in phases.items():
    for o in os_:
        check(VOL, o[0], o[0] + 256)
    (OUT / f"origins_{ph}.json").write_text(json.dumps([list(map(int, o)) for o in os_]))
    print(ph, len(os_), "new cubes", flush=True)
NEW.mkdir(exist_ok=True); (NEW / "0").mkdir(exist_ok=True)
for f in (".zattrs", ".zgroup", "0/.zarray"):
    if not (NEW / f).exists():
        (NEW / f).write_bytes((OLD / f).read_bytes())
allo = phases["A"] + phases["B"]
chunks = sorted({(cz, cy, cx) for o in allo for cz in range(o[0] // 128, o[0] // 128 + 2)
                 for cy in range(o[1] // 128, o[1] // 128 + 2) for cx in range(o[2] // 128, o[2] // 128 + 2)})
for c in chunks:
    check(VOL, c[0] * 128, c[0] * 128 + 128)
linked, todo = 0, []
for c in chunks:
    dst = NEW / "0/{}/{}/{}".format(*c); src = OLD / "0/{}/{}/{}".format(*c)
    if dst.exists():
        continue
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True); os.link(src, dst); linked += 1
    else:
        todo.append(c)
print(f"{len(chunks)} chunks: {linked} linked from existing, {len(todo)} to download ({len(todo) * 2 / 1024:.2f} GB)", flush=True)

def get(c):
    dst = NEW / "0/{}/{}/{}".format(*c); dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        try:
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(urllib.request.urlopen(f"{URL}/0/{c[0]}/{c[1]}/{c[2]}", timeout=120).read()); tmp.rename(dst); return 1
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return 0
        except Exception:
            time.sleep(3)
    return 0
t0 = time.time()
with ThreadPoolExecutor(16) as ex_:
    n = sum(ex_.map(get, todo))
print(f"downloaded {n} chunks in {time.time() - t0:.0f} s", flush=True)
