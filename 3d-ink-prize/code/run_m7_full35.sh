#!/bin/zsh
# Full 219-cube run of incrop + m7 averaged surface (M7_MODE=avg), then score next to incrop and recto. Cutoff 0.35 version, approved by Matt 12/16 7:40 PM: "All 219 at 0.35 (2.6 hr)".
cd ~/vesuvius-3d-ink
F=runs/full-0841; O=runs/m7/full_avg35; P=runs/m7/full35_progress.txt
mkdir -p $O
.venv/bin/python - <<'PY'
import json; u=json.load(open("runs/full-0841/incrop_out/umbilicus.json")); json.dump({"centre_yx":u["centre_yx"]},open("runs/m7/full_umb.json","w"))
PY
( while sleep 20; do k=$(ls $O/cubes 2>/dev/null | grep -c npz); echo "STAGE 1/2 incrop+m7avg35 | cube $((k+1))/219 | done $k" > $P; done ) & W=$!
BAND=0.35 M7_MODE=avg .venv/bin/python runs/m7/incrop_m7.py --volume data/p0841_full.zarr --volume-id 20250821151531 --voxel-um 9.366 \
  --origins repos/incrop-3d-ink/benchmark/origins_PHerc0841.json --out $O --device mps --villa repos/villa --umbilicus runs/m7/full_umb.json >> runs/m7/full35.log 2>&1
rc=$?; kill $W
[ $rc -ne 0 ] && { echo "FAILED incrop+m7 exited $rc" > $P; exit 1; }
echo "STAGE 2/2 scoring | cube 219/219 | done 219" > $P
.venv/bin/python - <<'PY' >> runs/m7/full35.log 2>&1
import re, sys, numpy as np
from pathlib import Path
R=Path.home()/"vesuvius-3d-ink"; sys.path.insert(0,str(R/"runs/full-0841"))
src=(R/"runs/full-0841/run_full.py").read_text()
src=src.replace('for name in ("incrop", "recto"):','for name in ("incrop", "recto", "incrop_m7avg", "incrop_m7avg35"):')
for a,b in (('"per_cube.csv"','"per_cube_m7_35.csv"'),('"scores.json"','"scores_m7_35.json"'),('"results.md"','"results_m7_35.md"'),('PROG.write_text(f"STAGE','(lambda *a: None)(f"STAGE')):
    src=src.replace(a,b)
src=src.split('if __name__ == "__main__":')[0]
g={"__name__":"m7score","__file__":str(R/"runs/full-0841/run_full.py")}; exec(compile(src,"run_full_m7","exec"),g)
d=R/"runs/full-0841/probs/incrop_m7avg35"; d.mkdir(parents=True,exist_ok=True)
for o in g["origins"]():
    f=R/"runs/m7/full_avg35/cubes"/("cube_{}_{}_{}.npz".format(*o)); dst=d/f"{g['cname'](o)}.npy"
    if dst.exists() or not f.exists(): continue
    with np.load(f) as z:
        v=np.zeros((256,)*3,np.float16)
        if "values" in z.files:
            m=np.unpackbits(z["mask_bits"]).astype(bool).reshape(256,256,256); v[m]=z["values"]
    np.save(dst,v)
g["score"]()
PY
[ -f $F/results_m7_35.md ] && echo DONE > $P || echo "FAILED scoring" > $P
