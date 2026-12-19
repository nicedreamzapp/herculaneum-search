# In-crop sheet reading for 3D ink detection

Submission for the Vesuvius Challenge 3D Ink Detection Prize.

## Summary
For each CT crop of at most 256³ voxels, we find the papyrus sheets inside the crop, flatten each one, read it with a
2D ink model, and write the ink back onto that sheet only. Overlapping crops are blended with a Hann window. The method
uses nothing from outside the crop except the scroll's umbilicus file, and the same weights and settings run on every
scroll.

On the PHerc0841 benchmark from villa PR #2877 it reaches a blended ink AUC of **0.849** over all 219 cubes, and
**0.874** pooled on a 20-cube subset where we compared every method side by side. Its ink also sits on the correct
sheet about three times more often than the strongest public baseline.

## Method
Per crop (256³ voxels, 9.366 µm):
1. **Sheets.** Two estimates of the recto surface band are averaged: the organisers' m7 surface model
   (`scrollprize/surface_m7_nnunet`) and atlas-mini-h-allowed (a DINOvol-backbone surface model trained only on
   ATLAS-15k patches outside the reserved regions). Sheet normals come from atlas; their sign (verso to recto) comes
   from the umbilicus. The averaged band is cut at 0.35 and split into individual sheets.
2. **Flatten and read.** Each sheet is sampled into a flat image stack along its normal, zoomed 1.18x so the papyrus
   texture matches the reader's training scale, normalised by median and MAD, and read with argus-v3 (2.5D ink reader,
   MIT), averaging the image with its horizontal flip.
3. **Write back.** Ink is written into 3D only on the voxels of the sheet it was read from, so it does not bleed into
   neighbouring wraps.
4. **Blend.** Crops are tiled at stride 128 and blended with a Hann window, which sums to exactly 1 at that stride.

All models run in full fp32 on every device, so CUDA and Apple MPS give the same output (checked below).

## Results
All AUCs use the PR #2877 scorer (Mann-Whitney AUC of the maximum over -4..+4 voxels along the labelled normal)
on PHerc0841 scan 20250821151531, which none of the models we use was trained on.

| Benchmark | Ours | recto-stos | incrop | stos |
|---|---|---|---|---|
| All 219 PR #2877 cubes, blended AUC | **0.849** | 0.768 (our run) / 0.812 (published, 3-segment) | 0.775 | 0.546 (published, 3-segment) |
| 20-cube subset, pooled AUC | **0.874** | 0.795 | 0.783 | |
| 20-cube subset, mean per-cube AUC | **0.780** | 0.702 | 0.736 | |
| 20-cube subset, AUC at the labelled point only (no ±4 band) | **0.798** | 0.621 | 0.655 | |
| Ink points whose strongest response is within 1 voxel of the labelled sheet | **48%** | 16% | 34% | |

Each step that went in was kept only if it raised pooled AUC on the 20-cube subset: averaging m7 with atlas sheets and
the 0.35 cutoff, argus-v3 instead of reader-v3 (0.838 to 0.856), and the 1.18x zoom (0.856 to 0.874).

**Single-sheet localisation.** recto-stos writes a nonzero value into about 85% of every crop, while ours writes only
on found sheets (about 33%). So simply counting test points that land on any predicted output flatters recto-stos
(86% against our 52%). Measured where the ink response actually peaks, ours is about three times tighter to the
labelled sheet, which is what the judges asked for.

**Readability.** On the hand-traced PHerc0841 sheets, letter strokes (a kappa and a u-shaped letter) appear as solid
ink in the right place but not yet as sharp strokes.

## What did not help
- Choosing per crop between incrop and recto-stos sheets: even with labels picking the better one, pooled AUC tops out
  at 0.782.
- A 3-reader ensemble, reader-v4, and output sharpening: no gain and no visibly sharper strokes.
- Fine-tuning argus-v3 on legal 9 µm labelled segments with BCE + Dice + clDice: mean per-cube AUC rose to about 0.81
  but pooled AUC fell to 0.860-0.869, and the letters looked the same. Not used.

## A finding for anyone training readers: the 9 µm ink targets look shifted
While preparing fine-tuning data we checked where the commonly used 9 µm ink targets (reader-v2-labels and fine-scan
ink maps carried onto native 9 µm segments) sit relative to the ink that argus-v3 sees in the volume. We cross-correlated
argus-v3's output with each target over shifts of -16..16 px on four ink-dense windows per segment.
- The human-drawn native 9 µm labels (PHerc0139 w035, w039, w040, w041) line up at (0, 0), correlation about 0.90.
- The targets on 9 of 9 training segments do not: their best alignment needs them moved up on 8 of 9 and left on 9 of 9,
  typically 3-6 px up and 4-8 px left (per-scroll medians: PHerc0139 (-3, -6), PHerc0814 (-6, -5), PHerc0500P2 (-1, -4)).
- The shift varies between windows (up to about 11-12 px), so it is not a single constant.
Caveat: argus-v3 was trained on some of these segments, so it is not a fully independent judge. But it matches the
human labels with no shift and cannot match these targets without moving them, which points at the targets. Training
with the targets moved by the per-scroll median did not, on its own, make our letters sharper (see above), but anyone
training on these labels may want to check alignment first.

## Running it
```
pip install -e .            # add [remote] to read volumes over HTTP
ink3d predict --volume <zarr path or URL> --umbilicus <file> [--z-start N --z-end M] --out ink.zarr [--device cuda|mps|cpu]
```
Weights download on first run from Hugging Face and are checked by digest (see WEIGHTS.md). Finished crops are skipped
on restart, and empty crops are skipped quickly.

Speed per 256³ crop: about 54 s on Apple M5 (MPS) and about 74 s on an NVIDIA T4.
CUDA vs MPS on the same two crops: correlation 0.999997, 99.9998% of ink voxels identical.

Preferred render: the output is already confined to sheets, so we suggest rendering it directly with a slab of
±4 voxels around the recto (the same band the benchmark scorer uses).

## Rule compliance
- **No reserved data.** No component we trained or tuned saw the top third of any of the 13 evaluation scans or any
  other scan of those regions. Every loader we used checks z-bounds against the reserved list. We never ran inference
  on reserved regions.
- **Training data.** The submitted pipeline contains no weights we trained; every model is used as released. The volumes
  and regions we read during development are listed with coordinates in DATA_MANIFEST.md.
- **Components.**
  - m7: named as allowed.
  - DINOvol: the organisers' checkpoint, named as allowed; downloaded from the organisers' repo, not redistributed.
  - atlas-mini-h-allowed: MIT, trained only on ATLAS-15k patches outside the reserved regions.
  - argus-v3: MIT, a weight average of four fine-tunes of reader-v3 (named as allowed) on reader-v2-labels (scrolls
    0139, 0500P2, 0009B, 0814, 0343P, 0172) plus renders of 0139, 1667, Paris 4 and 0814. None of these is an
    evaluation scroll, and its card states PHerc0841 and PHerc1447 were never used for training or selection.
- **Inference input.** One crop at a time plus the umbilicus file; crops are combined only by Hann blending.

## Credits and license
Builds on stos and the m7 surface model (ScrollPrize/villa), vesuvius-3d-recto-stos (ericnyt), incrop-3d-ink
(Grudgeboy), Lift9 (andreBurnt), atlas-mini-h-allowed (AlexanderSychev2005, after Qualzz's atlas-mini-h), argus-v3
(ruiconte), reader-v3 (domenicor046) and DINOvol (Vesuvius Challenge). Our code is MIT. Data and third-party weights
keep their own licenses (WEIGHTS.md, DATA_MANIFEST.md).
