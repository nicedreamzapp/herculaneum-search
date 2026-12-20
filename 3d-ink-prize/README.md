# 3D Ink Detection Prize: all our work

Our entry for the Vesuvius Challenge 3D Ink Detection Prize, published in full so anyone can read every method and
every attempt, including the ones that failed.

**Start here: [WRITEUP.md](WRITEUP.md)** (the method, results, negatives, rule compliance and how to run it).

Where we stand: on the villa PR #2877 PHerc0841 benchmark, our 3-segment mean AUC is 0.7815 on the 42% of points our
crops cover, below recto-stos's published 0.8117 on all points. Run by us on the same points with the same scorer, ours
ranks first (pooled 0.849 vs 0.768 recto-stos and 0.775 incrop), and its ink peaks within 1 voxel of the labelled sheet
for 48% of ink points (recto-stos 16%, incrop 34%). Letters are not yet readable. Details and known issues in WRITEUP.md.

## What is where

| Path | What it is |
|---|---|
| [WRITEUP.md](WRITEUP.md) | The main write-up |
| [ATTEMPTS.md](ATTEMPTS.md) | One line per attempt: date, the one change, the numbers, kept or dropped |
| [REVIEW-2026-12-18.md](REVIEW-2026-12-18.md) | A critical review of our own methods: what we did wrong, why letters are blobs, the plan |
| [RULES.md](RULES.md), [DATA_MANIFEST.md](DATA_MANIFEST.md) | The prize rules, every scan and region we touch |
| [archive/](archive/) | Older plans and drafts, superseded by WRITEUP.md |
| [WEIGHTS.md](WEIGHTS.md) | Every weight file the pipeline downloads, pinned and hash-checked, with licenses |
| [ink3d/](ink3d/) | The inference package (`pip install -e ink3d`, then `ink3d predict ...`) |
| [verify_z_bounds.py](verify_z_bounds.py) | The reserved-region guard (checks a scan and z range against the reserved top thirds) |
| [experiments/m7/](experiments/m7/) | 20-cube tests: surface averaging, cutoff, reader, zoom, fine-tune snapshots, comparison |
| [experiments/full-0841/](experiments/full-0841/) | Full 219-cube runs, picker test, sheet and offset checks |
| [experiments/snap/](experiments/snap/) | Snap-to-layer test (dropped) |
| [experiments/sheetcheck/](experiments/sheetcheck/) | Single-sheet localisation measurement |
| [experiments/blur/](experiments/blur/) | Why letters are blobs: reader on the hand-traced sheet, Phase 0 reads, the letter sweep |
| [experiments/letters/](experiments/letters/) | Letter tests on three sheets and the long letter strip |
| [training/](training/) | Fine-tune scripts, target building, the label offset note, training data manifest, figures |
| [results/2026-12-19/](results/2026-12-19/) | 12/19 results: judged-scan preflight, letter test, 0.914 repro, first PHerc1447 strip, MPS fix check |
| [runs/](runs/) | Earlier summaries and pictures (12/16 to 12/17) |

Scripts were written for our own machine and expect the project folder at `~/vesuvius-3d-ink` with the community
repos and data next to them; they are here so the methods can be read and reproduced, not as a polished tool. The
polished tool is `ink3d/`.

## Not included

Scan data, our cached predictions and all weights stay out of git (tens of GB, and the scans are the Vesuvius
Challenge's to distribute). Every weight is listed with its source and hash in WEIGHTS.md, and every training segment
with its source and coordinates in [training/TRAIN_MANIFEST.md](training/TRAIN_MANIFEST.md). Nothing here uses the
reserved regions of the 13 judged scans.

## Licenses

- **Our code:** MIT ([LICENSE](LICENSE), copyright 2026 Matt Macosko). Vendored code keeps its own license
  (ink3d/src/ink3d/_vendor/LICENSES/).
- **Third-party models.** The package downloads these at run time (pinned revisions, hashes in [WEIGHTS.md](WEIGHTS.md));
  each stays under its maker's own license, and none is redistributed here:
  - atlas-mini-h: MIT ([model card](https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed))
  - m7 surface model: Apache-2.0 ([model card](https://huggingface.co/scrollprize/surface_m7_nnunet))
  - argus-v3: MIT ([model card](https://huggingface.co/ruiconte/argus-v3))
  - DINOvol backbone under atlas-mini-h: no license is stated, see the
    [model card](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000)
- **Scan data and labels:** CC BY-NC 4.0, per the Vesuvius Challenge
  [open-data LICENSE](https://vesuvius-challenge-open-data.s3.amazonaws.com/LICENSE.txt), which the prize allows.
  Anything derived from the scans, including the pictures here, follows the same terms.
