#!/bin/zsh
# Waits until runs/m7/full35z_progress.txt reads DONE (rule: no MPS until the m7 full35z run is finished),
# then starts (or resumes from train/ckpt/last.pt) the argus-v3 fine-tune on MPS, budgeted to end by DEADLINE.
# Safe to run twice: exits if training is already running or train/DONE exists.
cd ~/vesuvius-3d-ink
P=runs/m7/full35z_progress.txt
DEADLINE=${DEADLINE:-2026-12-18T06:45}
EXTRA=${EXTRA:---shifted --lr 1e-5 --warmup 200 --freeze-up --steps-per-epoch 250 --stop-below 3}   # round 2 (12/17 evening diag, train/diag/)
[ -f train/DONE -o -f train/STOPPED_WORSE ] && { echo "$(date) train/DONE exists, nothing to do"; exit 0; }
pgrep -f "train/finetune_argus.py" >/dev/null && { echo "$(date) training already running"; exit 0; }
echo "$(date) launcher up (pid $$), waiting for $P == DONE"
while :; do
  s=$(cat $P 2>/dev/null)
  [ "$s" = "DONE" ] && break
  if [ ! -f train/progress.json ] || grep -q '"waiting' train/progress.json; then
    printf '{"stage": "waiting for m7 full35z to finish", "m7": "%s", "updated": "%s"}\n' "$s" "$(date +%H:%M:%S)" > train/progress.json
  fi
  sleep 60
done
echo "$(date) m7 DONE; starting training (deadline $DEADLINE) $EXTRA"
exec nohup nice -n 5 .venv/bin/python train/finetune_argus.py --device mps --workers 6 --deadline $DEADLINE ${=EXTRA} >> train/train_stdout.log 2>&1
