#!/bin/zsh
# Frozen pipeline (incrop + m7 avg, BAND 0.35, argus-v3, SCALE 1.18, frozen umbilicus) on the NEW strip cubes, niced.
cd ~/vesuvius-3d-ink
for PH in A B; do
  SCALE=1.18 READER=argus BAND=0.35 M7_MODE=avg nice -n 19 .venv/bin/python runs/m7/incrop_m7.py --volume data/p0841_letters.zarr \
    --volume-id 20250821151531 --voxel-um 9.366 --origins runs/letters/strip/origins_$PH.json --out runs/letters/strip/out_$PH \
    --device mps --villa repos/villa --umbilicus runs/m7/full_umb.json >> runs/letters/strip/run_$PH.log 2>&1 || { echo FAILED $PH; exit 1; }
  echo DONE $PH $(date +%H:%M)
done
