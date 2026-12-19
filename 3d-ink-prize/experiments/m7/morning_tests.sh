#!/bin/bash
# Waits for the overnight training to end, then scores every later snapshot + final on the 20-cube test.
cd ~/vesuvius-3d-ink
while kill -0 33201 2>/dev/null; do sleep 60; done
for s in $(ls train/ckpt/ | sed -n 's/snap_\([0-9]*\)\.pt/\1/p' | sort); do
  [ "$s" -le 2000 ] && continue
  [ -f runs/m7/s${s}_results.md ] && continue
  .venv/bin/python runs/m7/run_snap.py $s > runs/m7/s${s}_run.log 2>&1
done
.venv/bin/python runs/m7/run_snap.py last > runs/m7/slast_run.log 2>&1
echo ALLDONE > runs/m7/morning_done.txt
