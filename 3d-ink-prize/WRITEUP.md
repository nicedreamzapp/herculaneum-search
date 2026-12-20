# In-crop sheet reading for 3D ink detection

Submission for the Vesuvius Challenge 3D Ink Detection Prize.

## Summary
For each CT crop of at most 256³ voxels, we find the papyrus sheets inside the crop, flatten each one, read it with a
2D ink model, and write the ink back onto that sheet only. Overlapping crops are blended with a Hann window. The method
uses nothing from outside the crop except the scroll's umbilicus file, and the same weights and settings run on every
scroll.

On the PHerc0841 benchmark from villa PR #2877, scored the way recto-stos publishes it (mean over the three traced
segments), we reach **0.7815** on the points our crops cover, against recto-stos's published **0.8117** on all points.
We do not beat recto-stos on that statistic. Where every method was run by us on the same points with the same scorer,
ours ranks first (pooled, segment mean and per-cube mean), and its ink sits much closer to the labelled sheet: the
strongest response lands within 1 voxel of the sheet for 48% of ink points, against 16% for recto-stos and 34% for
incrop. Letters are not yet readable.

## Method
Per crop (256³ voxels, 9.366 µm):
1. **Sheets.** Two estimates of the recto surface band are averaged: the organisers' m7 surface model
   (`scrollprize/surface_m7_nnunet`) and atlas-mini-h-allowed (a DINOvol-backbone surface model trained only on
   ATLAS-15k patches outside the reserved regions). Sheet normals come from atlas; their sign (verso to recto) comes
   from the umbilicus. The averaged band is cut at 0.35 and split into individual sheets.
2. **Flatten and read.** Each sheet is sampled into a flat image stack along its normal, zoomed 1.18x on a 9.366 µm scan
   (1.18 × voxel µm / 9.366 in general, so the reader always sees 7.937 µm pixels) so the papyrus texture matches the
   reader's training scale, normalised by median and MAD, and read with argus-v3 (2.5D ink reader,
   MIT), averaging the image with its horizontal flip.
3. **Write back.** Ink is written into 3D only on the voxels of the sheet it was read from, so it does not bleed into
   neighbouring wraps.
4. **Blend.** Crops are tiled at stride 128 and blended with a Hann window multiplied by each crop's sheet mask, then
   divided by the summed weight. Where only one crop found the sheet, that crop's value is used at full weight, including
   near its edge.

Models run in fp32 for the reference output (`--precision fp32`); the official run uses fp16 on CUDA (see Official run below). CUDA and Apple MPS gave the same fp32 output (checked below).

## Results
All AUCs use the PR #2877 scorer (Mann-Whitney AUC of the maximum over -4..+4 voxels along the labelled normal)
on PHerc0841 scan 20250821151531. The ink reader we use, argus-v3, was not trained or selected on PHerc0841 according
to its model card. We have not confirmed the same for the surface models (m7, atlas-mini-h, and the DINOvol backbone,
which is self-supervised on broad scan data).

**Coverage.** The 219 cubes are incrop's crop origins, not a list from PR #2877. They cover 25,072 of the 60,213
benchmark points (42%): 14,009 of 30,905 on segment 213127, 599 of 18,750 on segment 214732 and 10,464 of 10,558 on
segment 022814. Every number of ours below is on those covered points only.

**Published numbers (not like for like).** Different points, crops and hardware, shown so the reader can place us.

| Statistic | Ours | recto-stos | incrop | stos |
|---|---|---|---|---|
| Headline AUC | 0.7815 (PR #2877, 3-segment mean, covered 42% only) | 0.8117 (published, PR #2877, 3-segment mean, all points) | 0.86 (published, on incrop's own strip benchmark, not PR #2877) | 0.546 (published in the recto-stos README, 3-segment mean, all points) |

**Like for like, same 219 cubes, same covered points, same scorer, all run by us.**

| Statistic | Ours | recto-stos (our run) | incrop (our run) |
|---|---|---|---|
| Mean of the 3 segment AUCs | **0.7815** | 0.6365 | 0.6931 |
| Pooled AUC over all covered points | **0.849** | 0.768 | 0.775 |
| Mean per-cube AUC | **0.772** | 0.679 | 0.756 |

Our pooled 0.849 is a different statistic from recto-stos's published 0.8117 and must not be compared with it. Most of
our pooled gain is between cubes: the per-cube mean, which measures ranking inside a cube where letters live, moved only
from 0.756 (incrop base) to 0.772 across all our changes, while pooled moved from 0.775 to 0.849.

Our run of recto-stos (0.768 pooled) used incrop's stride-128 crop origins, fp32 on Apple MPS, and only the covered
points; recto-stos's published run uses its own stride-192 global grid (163 crops), bf16 on CUDA and all points, and
reports the segment mean. We have not reproduced their 0.8117, so part of the gap may be our setup of their method.

**Like for like, 20-cube subset, same points (16,111; 14 cubes carry scored points), same scorer, all run by us.**

| Statistic | Ours | recto-stos (our run) | incrop (our run) |
|---|---|---|---|
| Pooled AUC | **0.874** | 0.795 | 0.783 |
| Mean per-cube AUC | **0.780** | 0.702 | 0.736 |
| AUC at the labelled point only (no ±4 band) | **0.798** | 0.621 | 0.655 |
| Ink points whose strongest response is within 1 voxel of the labelled sheet | **48%** | 16% | 34% |

These 20 cubes were also used to choose every setting, so the 0.874 is a selected number; the 219-cube results above
are the fairer estimate. Each step that went in was kept only if it raised pooled AUC on this subset: averaging m7 with
atlas sheets and the 0.35 cutoff, argus-v3 instead of reader-v3 (0.838 to 0.856), and the 1.18x zoom (0.856 to 0.874).

**Single-sheet localisation (like for like).** recto-stos writes a nonzero value into about 85% of every crop, while
ours writes only on found sheets (about 33%). So simply counting test points that land on any predicted output
flatters recto-stos (86% against our 52%). Measured where the ink response actually peaks, 48% of our ink points are
within 1 voxel of the labelled sheet: three times recto-stos (16%) and 1.4 times incrop (34%). The other half of our
ink points still peak 2 or more voxels off the sheet.

**Readability.** On the hand-traced PHerc0841 sheets, letter strokes (a kappa and a u-shaped letter) appear as solid
ink in the right place but not yet as sharp strokes. Reading the hand-traced mesh of segment 213127 directly with our
read gives 0.814 on the points where our local copy of the CT has data (45% of that sheet; 0.538 over all its points,
most of which have no CT in our copy). The published mesh read of that sheet with reader-v3 in PR #2877 is 0.914. This
0.10 gap is open: until we reproduce 0.914 we cannot say whether the blur comes from the reader or from our sampling.

## What did not help
- Choosing per crop between incrop and recto-stos sheets: even with labels picking the better one, pooled AUC tops out
  at 0.782.
- A 3-reader ensemble, reader-v4, and output sharpening: no gain and no visibly sharper strokes.
- Fine-tuning argus-v3 on legal 9 µm labelled segments with BCE + Dice + clDice: mean per-cube AUC rose to about 0.81
  but pooled AUC fell to 0.860-0.869, and the letters looked the same. Not used.

## A finding for anyone training readers: the 9 µm ink targets look locally mis-registered
While preparing fine-tuning data we checked where the commonly used 9 µm ink targets (reader-v2-labels and fine-scan
ink maps carried onto native 9 µm segments) sit relative to the ink that argus-v3 sees in the volume. We cross-correlated
argus-v3's output with each target over shifts of -16..16 px on four ink-dense windows per segment.
- The human-drawn native 9 µm labels (PHerc0139 w035, w039, w040, w041) line up at (0, 0), correlation about 0.90.
- The targets on 9 of 9 training segments do not: their best alignment needs them moved up on 8 of 9 and left on 9 of 9,
  typically 3-6 px up and 4-8 px left (per-scroll medians: PHerc0139 (-3, -6), PHerc0814 (-6, -5), PHerc0500P2 (-1, -4)).
- The shift varies between windows (up to about 11-12 px), so it is not a single constant.
Caveat: argus-v3 was trained on some of these segments, so it is not an independent judge, and we have not yet run a
check without it (for example, correlating the human labels directly with the fine-scan maps). Because the offset
changes from window to window, it looks more like local registration error of the fine-scan maps onto the 9 µm
canvas than one fixed shift; treat this as a lead to check, not a settled result. Training
with the targets moved by the per-scroll median did not, on its own, make our letters sharper (see above), but anyone
training on these labels may want to check alignment first.

## Running it
```
pip install -e .            # add [remote] to read volumes over HTTP
ink3d predict --volume <zarr path or URL> --umbilicus <file> [--z-start N --z-end M] --out ink.zarr [--device cuda|mps|cpu] [--precision auto|fp32|fp16|bf16|tf32]
```
Weights download on first run from Hugging Face and are checked by digest (see WEIGHTS.md). Finished crops are skipped
on restart, and empty crops are skipped quickly.

Speed per 256³ crop in fp32: about 33 s on Apple M5 (MPS) in a large run and an estimated 17 s on an NVIDIA A100 (56 s
on the M5 and 74 s on a T4 before the 12/19 speed changes, which leave the output unchanged). The default precision is
now fp16 on CUDA and MPS (fp32 on CPU): about 18.5 s per crop on the M5, an estimated 4 to 9 s on an A100. See
Precision below and Known issues for cost per volume.
CUDA vs MPS on the same two crops: correlation 0.999997, 99.9998% of ink voxels identical.

Preferred render: the output is already confined to sheets, so we suggest rendering it directly with a slab of
±4 voxels around the recto (the same band the benchmark scorer uses).

## Rule compliance
- **No reserved data.** No component we trained or tuned saw the top third of any of the 13 evaluation scans or any
  other scan of those regions. Every scan region we read during development was checked against the reserved list
  with verify_z_bounds.py, and every training segment's 3D bounding box was checked before download (listed in
  training/TRAIN_MANIFEST.md). Not every published script calls the guard itself (see Known issues). We never ran
  inference on reserved regions.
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

## Prize rules compliance
- **Crop size.** 256 voxels = 2.40 mm at 9.362 um and 2.21 mm at 8.64 um, under the 2.5 mm limit on all 13 judged scans.
  `ink3d` refuses any voxel size above 9.765625 um, so the limit holds by construction.
- **No outside information.** Every stage (atlas-mini-h windows, m7 windows, sheet sampling, argus-v3, splat) reads only
  inside the crop; out-of-crop samples are zero and masked. Inputs are the crop plus the umbilicus file, and crops are
  combined only by Hann blending. The one read past the crop edge is the coarse low-resolution check that decides whether
  to skip an empty crop; it cannot change a non-empty result.
- **Same method on every scroll.** Same weights (pinned by revision and sha256) and same settings everywhere. Zoom is a
  fixed formula of the voxel size (1.18 x voxel um / 9.366), which keeps the reader at a constant physical resolution.
- **No training on reserved regions.** We trained nothing in the package. Each model's training data and provenance is in
  DATA_MANIFEST.md, and every region we read was checked with the reserved-region guard (verify_z_bounds.py).
- **Deliverables.** Inference script (`ink3d predict`, whole volume or z-range), run instructions (ink3d/README.md),
  this write-up, and the data and training-region lists (DATA_MANIFEST.md, training/TRAIN_MANIFEST.md).
- **Licenses.** Our code is MIT, each third-party model keeps its own license, and scan data is CC BY-NC 4.0 (see README.md).

## Official run (precision and command)
The official judged run uses **fp16 on a CUDA GPU** (the `auto` default on CUDA; stated explicitly below so it does not
depend on hardware detection). The check that fp16 does not cost letters is in results/2026-12-19/ and the Precision
section below (cl-F1@6 0.2362 vs 0.2420, AUC 0.7937 vs 0.7932 on PHerc0841 sheet 213127). Command per scan:

    ink3d predict --volume <scan.zarr> --umbilicus <umbilicus file> --out ink.zarr --device cuda --precision fp16

`--precision fp32` is also available and gives output identical to the earlier fp32-only ink3d (max difference <= 1e-6 on
the 8-crop identity region); fp32 is the reference for the scored numbers in this write-up. The same settings apply to
every scan.

## Precision (added 12/19)
`--precision` picks how the three models (atlas, m7, argus) run: `fp32` (the reference; bit-identical to earlier ink3d),
`fp16` or `bf16` (torch autocast around the model forwards only; softmax/sigmoid, blending, sheet splitting and
splatting stay fp32) and `tf32` (fp32 weights, TF32 tensor cores, CUDA only). Default `auto` = fp16 on CUDA and MPS,
fp32 on CPU. The precision is part of the crop cache key, so crops from different precisions never mix in one output.

Letter check before changing the default (PHerc0841 sheet 213127, the 384³ block with the most human label inside the
scored mask, 150,462 scored pixels, 61,071 label pixels, full pipeline on the M5, fixed threshold 0.70):

| precision | cl-F1@6 | AUC | pixel flips vs fp32 | M5 s/crop |
|---|---|---|---|---|
| fp32 | 0.2420 | 0.7932 | 0 | 39.6 |
| fp16 | 0.2362 | 0.7937 | 0.17% | 21.9 |
| bf16 | 0.2370 | 0.7939 | 2.98% | 21.9 |

AUC moves by under 0.001 and cl-F1 by 0.006, inside our 0.01 bar; on one block the cl-F1 noise is about 0.02 (the sign
flips with the sampling radius), so this shows no letter loss, not a proven zero. fp16 is 1.8x faster end to end on
the M5. fp16 moves surfaces slightly: on the 8-crop identity region 0.99% of mask voxels differ and 2 of 8 crops gain
one or two sheets. Use `--precision fp32` to reproduce the scored results exactly.

## Known issues
- **Zoom now follows the voxel size (fixed 12/19); 8.64 µm results still untested.** The reader zoom is
  1.18 × voxel_um / 9.366 (read from the scan metadata or name, or `--voxel-um`), so the reader always sees 7.937 µm
  pixels: exactly 1.18 on PHerc0841 (output unchanged), 1.1795 on the nine 9.362 µm judged scans (same 453-pixel
  grid), 1.0885 on the four 8.64 µm scans (PHerc0268, 0800, 1218, 1447). We kept the 1.18 anchor instead of
  voxel_um / 7.9 because that gives 1.1856 at 9.366 µm and would change the frozen output. The rule is not yet
  validated on scored 8.64 µm data. The pyramid level is now chosen by physical voxel size (7.5 to 9.765 µm, else refused: a 256-voxel crop may not exceed 2.5 mm, so coarser voxels are refused outright).
- **Barely run on a judged scan.** Every setting comes from PHerc0841, which is not judged. The only judged-scan
  run so far is one legal PHerc1447 strip (35 crops, AUC 0.827, see [results/2026-12-19/](results/2026-12-19/)). A
  metadata preflight of all 13 judged scans is in [results/2026-12-19/PREFLIGHT.md](results/2026-12-19/PREFLIGHT.md) (`ink3d preflight` does the same per scan).
- **Data types (checked 12/19).** All 13 judged scans are uint8 (metadata), so the uint8 path is unchanged. Other
  types no longer stop the run: a validated conversion (exact cast, ÷257 or >>8 when the sample proves it exact,
  else a linear map of the sample's nonzero p1/p99 onto PHerc0841's 17/182, rejected if the median misfits) is
  documented in ink3d/README.md.
- **Umbilicus.** The centre is taken per z slice and the CLI warns when a region leaves the umbilicus z range. Public
  umbilicus files exist for 8 of the 13 judged scans; none reaches the bottom 1,200 to 2,140 slices. For the other five
  (PHerc0191, 0257, 0268, 1218, 1545) `ink3d umbilicus` (added 12/19) estimates one from low-res (16x) z slices that lie
  wholly below the reserved start, and extrapolates into the reserved z range without reading it. Checked against the
  8 official files, the error is large: mean 442 voxels (max 1,450) in the read z range and mean 878 (max 2,023) in
  the extrapolated reserved range; a per-slice mask centroid scores 491 / 903, and holding the official legal points
  constant scores 993 in the reserved range, so the extrapolation is near what the legal data allows. The centre only
  picks which side of a sheet is the recto, so the error matters for sheets within about that distance of the true
  centre. Estimates for the five scans are in results/2026-12-19/umbilicus/ (VALIDATION.md has the per-scroll table).
- **Reserved regions in the CLI (fixed 12/19).** `ink3d predict` refuses any region reaching the reserved top third
  of the 13 judged scans, and any other scan of those scrolls, unless `--i-am-the-judge` is passed (the judges must
  run there). Crop files now carry a key of the weight digests and every output-changing setting, so a rerun never
  reuses crops made with other weights, zoom, level or intensity rule.
- **m7 on Apple MPS was not repeatable (found and fixed 12/19).** The m7 nnU-Net forward on MPS is occasionally wrong (the same window gave logits up to 0.54 apart on a few repeats), which moved tens of mask voxels in a crop between two runs of the same code. ink3d now runs each m7 window on MPS until two passes agree bit for bit (about 5 s more per crop; CPU and CUDA unchanged). After the fix, three runs agree to 3e-7 with identical masks and PHerc0841 cube 14080_3328_3840 matches the frozen research output to 3e-7; cube 14080_3200_3840 differs from the research output in 63 of 5.4 million ink voxels, most likely a bad m7 pass in the research run itself. The scores were made before this fix, so a few such voxels may be in them.
- **Speed (12/19).** Measured per crop on the M5 (PHerc0841): atlas 35.6 s, m7 9.8 s (two passes per window on MPS),
  argus 10.4 s, rest 0.6 s, total 56 s. Three exact changes: neighbouring crops reuse the atlas windows they share
  (10.1 of 27 windows recomputed per crop in a large run with the default 8 GB cache), all-zero m7 windows are
  computed once, and argus windows are cut on the CPU while the GPU runs. A crop now costs about 33 s on the M5 and an
  estimated 17 s on an A100 (the measured T4 74 s scaled by the FP32 peak ratio 19.5/8.1; TF32 is off). PHerc0841
  output old vs new code: max abs diff 3e-7, masks and sheet counts identical (the same as two runs of the old code).
  Batching windows was tried and dropped: no speed gain on MPS and a 2e-5 difference. Crops an 8x-coarser level shows
  empty are no longer read (I/O only; checked on 30 border crops, all truly empty). The reserved third of a judged scan
  holds about 37,000 to 157,000 crops touching the scroll (extrapolated from the top legal slab), i.e. about 170 to 730
  A100 hours per scan in fp32 (was 320 to 1,340); only PHerc1218 and 1545 come under 200 (results/2026-12-19/PREFLIGHT.md).
  The judges' 5 regions per scroll are what the run is sized for.
- **fp16 default and A100 cost (12/19, estimated, not measured).** With the fp16 default (see Precision) the M5 runs a
  crop in about 18.5 s instead of 33 s. No A100 was used: the A100 figures start from the fp32 estimate above (measured
  T4 times FP32 peak ratios) and assume tensor cores speed up only the convolution/matmul share of each model (0.7 to
  0.9) by a realistic 3 to 8x, a factor of 0.23 to 0.54, i.e. about 4 to 9 s per crop and about 40 to 395 A100 hours per
  scan's reserved third (all 13 under 200 at the optimistic end, 11 of 13 at the pessimistic end; PHerc0268 and 0800
  are the ones that may stay over). These need a real A100 timing before they are relied on.
- **Mesh-read gap.** Our read of the hand-traced 213127 sheet scores 0.814 (on points with CT) against the published
  0.914; our read of the kappa sheet 022814 scores 0.777 against the published 0.830. Not explained yet.
- **Training script z check.** training/finetune_argus_thin.py line 97 passes surface-volume layer indices (4 to 25)
  to the z guard instead of scan z, so that call cannot fail. It is training code only, not used in inference. The
  training segments are all from PHerc0139, PHerc0814 and PHerc0500P2, none of which is a judged scroll, and their
  scan bounding boxes were checked separately (TRAIN_MANIFEST.md), so no reserved data was read. Some other published
  scripts (for example experiments/m7/incrop_m7.py, training/targets_tools/build_targets.py) do not call the guard;
  they read PHerc0841 or those same training scrolls.
- **Fine-tune hold-outs are wraps, not scrolls.** The held-out sheets used to judge our fine-tunes are other wraps of
  the scrolls the readers were trained on (PHerc0139, 0814, 0500P2). Any sharpening seen there says nothing yet about
  PHerc0841 or a judged scroll.

## Credits and license
Builds on stos and the m7 surface model (ScrollPrize/villa), vesuvius-3d-recto-stos (ericnyt), incrop-3d-ink
(Grudgeboy), Lift9 (andreBurnt), atlas-mini-h-allowed (AlexanderSychev2005, after Qualzz's atlas-mini-h), argus-v3
(ruiconte), reader-v3 (domenicor046) and DINOvol (Vesuvius Challenge). Our code is MIT. Data and third-party weights
keep their own licenses (WEIGHTS.md, DATA_MANIFEST.md).
