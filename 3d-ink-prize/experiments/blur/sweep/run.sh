#!/bin/bash
cd ~/vesuvius-3d-ink
run(){ TAG=$1 SCALE=$2 STEP=$3 OFFSETS=$4 .venv/bin/python runs/blur/sweep_read.py 2>&1 | tail -1 | sed "s/^/$1 /"; }
run base118     1.18 1.0 0
run zoom2       2.0  1.0 0
run zoom3       3.0  1.0 0
run thin05      1.18 0.5 0
run thin05z2    2.0  0.5 0
run thick15     1.18 1.5 0
run off-2_0_2   1.18 1.0 -2,0,2
run off-2       1.18 1.0 -2
run off+2       1.18 1.0 2
run best_combo  2.0  0.5 -2,0,2
echo ALLDONE
