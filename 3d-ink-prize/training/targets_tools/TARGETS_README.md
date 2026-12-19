# Continuous 9.362 um ink targets (Phase 2 training data), built 2026-12-17

## What is here
- `<scroll>/<seg>/target.npy`: float16 (H, W), 0..1, on the segment's 9.362 um surface-volume grid (same H, W as
  `surface-volumes/...zarr/0`, label layer z=14). Built from the RAW continuous fine-scan ink map (2.399 um for
  PHerc0139/0814, 2.215 um for PHerc0500P2; file named in meta.json) by exact area-weighted averaging (banded sparse
  weight matrices, non-integer factor), uint8/255, no threshold.
- `mask.npy`: uint8, reader-v2 supervision mask (z=14) > 0.
- `mask_soft.npy`: uint8, `mask.npy` PLUS the band reader-v2 left unsupervised (64/255 < target < 0.5), only band
  components touching the supervised area. Adds 7.5% more pixels overall. **Use this one with the continuous target**
  (see finding 2).
- `meta.json`: source files, scale, shapes, Dice vs reader-v2, pixel counts.
- `split.json`: train / held_out / human_eval lists.
- `compare/*.png`: one per scroll, 1500 px crop. Top row: reader-v2 binary | our continuous target | surface volume
  layer 14 (1-99.5 pct stretch). Bottom row: 4x zoom of the centre 375 px.
- `tools/`: `build_targets.py all`, `add_soft_mask.py`, `split_and_compare.py`, `probe_native9.py`. CPU only.

## Counts
46 / 46 reader-v2 segments built (PHerc0139 20, PHerc0814 8, PHerc0500P2 18), none skipped. 6.7 GB.

## Findings (read before training)
1. **Scale.** The nominal ratio 9.362 / fine_um (3.9025 or 4.2266) does NOT line up: it drifts 3+ px across the canvas
   (Dice vs reader-v2 0.66-0.82, best quadrant shifts up to (3,3) px). The ratio fine_map_shape / canvas_shape per axis
   (e.g. 3.8915 x 3.8905 on 0814 161630, 4.2212 x 4.1987 on 0500P2 204953) reproduces reader-v2's labels EXACTLY:
   Dice 1.0000 on all 46 segments (target >= 0.5 vs label, inside the mask). So that is what we used; the nominal
   ratio is kept in meta.json as `nominal_voxel_ratio`. A check against argus-v3's native 9.362 um prediction could not
   tell the two apart (its blobs are too wide), so "canvas ratio = reader-v2's own registration" is the evidence.
   No segment is flagged (< 0.8).
2. **reader-v2's mask removes exactly the edge band.** Inside `mask.npy` there is no target value between 0.2529 and
   0.5: reader-v2 marked every pixel with fine-map mean in (64/255, 128/255) as unsupervised. That band is where the
   continuous target differs from the binary one, so training the continuous target on `mask.npy` is the same as
   training on reader-v2 labels plus a soft floor. Use `mask_soft.npy`.
3. **Background floor.** The fine-scan model never outputs 0 on papyrus: median target in non-ink is 0.129-0.133
   (uint8 ~31-34). Either rescale `(t - 0.13) / 0.87` clipped to 0..1 before the loss, or expect the reader to learn
   a 0.13 floor.
4. **Sharpness (my read).** The continuous targets are NOT thinner than reader-v2: reader-v2 is the 0.5 contour of
   the very same field, and the fine-scan maps themselves are blobby (letters are rounded blobs at 2.4 um already).
   What the continuous target adds is soft edges and faint sub-threshold strokes that reader-v2 dropped entirely
   (visible in the PHerc0814 zoom: a faint letter-like shape at ~0.4 with no label at all). For truly thinner strokes
   the source would have to be a sharper map (the 1.129 um maps agreed with reader-v2 at only Dice 0.44 in Phase 1,
   not checked here).

## Split (`split.json`)
- held_out (8): PHerc0139 w055, w056, w057, w058, w059 (w047 was asked for but is not in the downloaded set);
  PHerc0814 20250926051122 (most reader-v2 ink px, 14.3 M; note it is also the biggest 0814 segment, ~25% of 0814);
  PHerc0500P2 20250611170257-00308 and 20250611132918-00302 (most ink px).
- train (38): everything else.
- human_eval (5): PHerc0139 w035, w039, w040, w041, w044, the ink_9um human-drawn native 9 um labels. No target
  built; never train on them.

## Rules kept
Only segments in data/train/TRAIN_MANIFEST.md (all passed verify_z_bounds); inputs read-only; CPU only, nice 10.
