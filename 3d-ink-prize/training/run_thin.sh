#!/bin/zsh
# Thin-target retrain (approved 12/18 4:09 PM). Restart-safe: resumes from train_thin/ckpt/last.pt if present.
cd ~/vesuvius-3d-ink
[ -f train_thin/DONE ] && { echo "$(date) train_thin/DONE exists"; exit 0; }
pgrep -f "n/python train/finetune_argus_[t]hin" >/dev/null && { echo "$(date) already running"; exit 0; }
echo "$(date) launching thin retrain"
exec nohup caffeinate -i nice -n 5 .venv/bin/python train/finetune_argus_thin.py --device mps --workers 6 --out train_thin \
  --deadline 2026-12-19T06:30 --thin --shifted --lr 1e-5 --warmup 200 --freeze-up --steps-per-epoch 250 >> train_thin/train_stdout.log 2>&1
