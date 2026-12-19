> Superseded by WRITEUP.md

# Plan: a sharper ink reader (written 12/17/2026)

Deadline Jan 10 2027 11:59 PM PT. Today Dec 17 = 24 days.
Rules at the top: no data from reserved regions (top third of each GP scan) in any form; one frozen method; crop-only
inputs (2.5 mm max); code + weights + training data public under an open license by the deadline; every run logged.

## Why
Our 3D pipeline reached blended pooled AUC 0.844 on the 42% of PHerc0841 points our 219 cubes cover (not comparable
with recto-stos's published 0.81, a 3-segment mean on all points; see WRITEUP.md). But the prize is judged on readable
letters, and on 12/17 the argus-v3 reader run on the HAND-TRACED sheet still gave a thick blob for the kappa. At the
time we read this as the reader's limit, not our sheets; that is not proven, because our mesh read is still about 0.10
below the published mesh read (WRITEUP.md, Known issues).

## What we depend on
- Scroll Prize public scans and ink labels (scrollprize datasets, reader-v2-labels, ink_9um). It's the contest's own
  data, so nothing replaces it.
- Public open-licence weights: argus-v3, reader-v3, reader-v4 (MIT), atlas-mini-h, m7, DINOvol. Ours to fine-tune
  and re-release.
- Open-source code: villa, incrop, recto-stos. Already cloned on the M5.
- Compute: the M5 only (MPS). No cloud GPUs.

## Phase 0: cheap bets, before any training (Dec 17–18, ~2 hours total)
Each one is scored on the same 20 cubes plus the traced-kappa picture, so the change is the only difference.
1. **Scale match (~30 min).** Most reader training data is 7.9–8.6 um; PHerc0841 is 9.37 um, so letters look about
   15% smaller to the reader. Zoom each sheet 1.18x before reading and shrink the result back.
2. **Reader ensemble (~45 min).** Average argus-v3 + reader-v4 + reader-v3, loaded through recto's loader (villa's
   loader fails on Mac for two of them).
3. **Sharpen the output (~15 min, no rerun).** A thinning and contrast step on saved ink maps, judged by eye on
   the letter pictures.
Keep whatever wins. If any picture shows a recognisable letter, that alone is worth a GitHub update.

## Phase 1: training data (Dec 18–19, ~1 day, mostly download)
- Pull the native ~9.36 um labelled segments listed in recto-stos's training-region table (PHerc0139, 0814,
  0500P2 9.362 um segs) plus their ink labels. Lower regions only, each z range checked with verify_z_bounds before
  download, and every coordinate written into DATA_MANIFEST.md.
- Sharper targets: where a 2.4 um fine scan of the same papyrus exists (the table lists 0139, 0814, 0009B, 0500P2), use
  the fine-scan ink maps as labels. They show thin strokes; the 9 um labels are fat.

## Phase 2: fine-tune argus-v3 for sharpness (Dec 20–28, M5 training runs overnight)
- Start from argus-v3 (MIT); fine-tune on 9.36 um inputs → fine-scan (thin-stroke) targets.
- Loss that rewards thin edges (Dice + boundary term), not only per-pixel BCE.
- Held-out check every night: the traced kappa / mu pictures and 20-cube AUC, never PHerc0841 data for training.
- **Gate, Dec 28:** the new reader must beat argus-v3 on BOTH the 20-cube AUC and how the letter pictures look. If
  not, we stop training and ship the 0.844 pipeline plus the Phase 0 winners. No second model attempt.

## Phase 3: freeze and evaluate once (Dec 29–Jan 4)
- Lock weights and settings; one run over all 219 cubes plus wider legal PHerc0841 areas, with letter renders for the
  write-up.

## Phase 4: ship (Jan 5–9, submit by Jan 9)
- Public repo: code, weights, DATA_MANIFEST with coordinates, one-command whole-volume / z-range script, write-up with
  renders. Fresh-clone test. Submit the Google Form a day early.

## Honest odds
- Winning outright needs 10+ readable letters in 5 hidden regions; nobody has shown that. Long shot.
- A share of the prize ("all or part ... to the strongest submissions") is realistic if we are clearly among the best
  on readable output. Phase 0 + 2 is what moves that.
- The M5 trains much slower than the A100s other teams use, so Phase 2 is a few overnight runs, not dozens.

Same rules at the bottom: no reserved regions, one frozen method, crop-only inputs, public by the deadline, every run logged.
