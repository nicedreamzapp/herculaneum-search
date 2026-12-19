> Superseded by WRITEUP.md

# Plan: 3D Ink Detection Prize ($150K, due Jan 10 2027 11:59 PM PT)

Hard rules at the top: never touch a reserved region (top third of the 13 GP scans, plus any scan of the same place);
one frozen method for every scroll; nothing outside the 256³ crop except the umbilicus; every run is planned and
logged before it starts. (Full rules: RULES.md.)

## Where the field stands (Dec 16 2026, from the repos)
- **Pure 3D models are near chance at 9 µm.** stos AUC ~0.55 on PHerc0841, Lift9 (stos fine-tuned) 0.58, both ~0.54 on 1447.
- **Leaders find the sheet inside the crop, then read it with a 2D reader.**
  - ericnyt/vesuvius-3d-recto-stos: 0.81 on 0841, 0.74–0.76 on 1447, 0.90 on 0139 (as published by the author).
  - Grudgeboy/incrop-3d-ink: 0.86 on 0841, 0.81 on 1447 (as published by the author, on its own benchmark, not PR #2877).
  - The same reader on a real hand-made mesh gets 0.875, so in-crop surface quality is almost the whole gap.
- **Nobody has shown readable text yet**, and readable text is what wins. incrop's own notes: 1–2 letters.
- AUC numbers from different repos aren't comparable (different points and bands). We re-score everything on one benchmark.

## Our bet
1. **Better in-crop sheets.** Fuse the three surface signals the rules allow inside a crop (structure-tensor normals, the
   atlas/m7 surface model, and the umbilicus for winding direction), so flattened sheets get close to mesh quality. This
   attacks the 0.81 → 0.875 gap directly.
2. **Several readers, one sheet.** Average reader-v3, reader-v4 and argus-v3 on the same flattened sheet, so different
   models' errors cancel. (stos/Lift9 is one model family, not an ensemble.)
3. **Letters, not AUC.** Score on rendered, flattened text using the lower two-thirds of the GP scans, where meshes and
   labels exist and the scanner settings match the judges' data. Our proxy: how closely our in-crop output matches the
   reader-on-real-mesh output on the same patch, plus a count of consecutive letters we can see.
4. **Clean post-processing** from the audits: Hann-window blending (24% fewer seams), surface-consistency filtering
   (+0.085 AUC reported), single-sheet write-back so ink doesn't bleed across wraps.

## What we depend on
- **Vesuvius open data, Hugging Face weights, GitHub repos.** It's their contest, so there's no substitute; we mirror every
  file we use onto the M5 the day we fetch it.
- **No cloud GPU.** The judges run our script on the eval scrolls, so we only develop and validate on the M5 (MPS). If a
  repo is CUDA-only, we port that piece to plain torch.
- **Their Google Form and Discord** for submitting. That's required by the rules; nothing to replace.

## Day by day (today is Wed Dec 16)
**Dec 16–17 · Setup (M5)**
- [ ] Project venv with torch on MPS; clone villa, recto-stos, incrop, Lift9.
- [ ] Mirror the stos, reader-v3/v4, argus, atlas/m7 and dinovol weights.
- [ ] Fetch the z-size of each of the 13 eval volumes (metadata only) and fill the reserved z-ranges in DATA_MANIFEST.md.
- [ ] `verify_z_bounds.py`: refuses any crop that touches a reserved range. Every loader calls it.

**Dec 18–21 · Reproduce on our hardware**
- [ ] Get the PR #2877 PHerc0841 benchmark cubes and the 1447 w058/w060 labels; confirm they sit outside the top third.
- [ ] Run recto-stos and incrop on the same cubes, one scorer. Targets: ~0.81 and ~0.86. Write down the seconds per crop on the M5.
- [ ] Contamination audit: confirm no reader training label comes from a reserved region (recto-stos ships an audit; rerun it).

**Dec 22–29 · Build our edge**
- [ ] Surface fusion (bet 1), scored against the mesh surface on lower-third GP patches.
- [ ] Reader ensemble (bet 2) and post-processing (bet 4).
- [ ] Letter test (bet 3) on held-out lower-third patches that we never use for choosing settings.

**Dec 30 · Gate.** If our pipeline doesn't beat the best baseline on both AUC and visible letters, we stop building and
ship the best baseline plus our post-processing. No second try at a new model.

**Dec 31–Jan 5 · Freeze and evaluate once**
- [ ] Lock weights and settings. Run one pass over all held-out patches; renders go into the write-up.

**Jan 6–9 · Ship**
- [ ] Public repo (MIT): code, weights, DATA_MANIFEST with coordinates, one-command whole-volume / z-ROI script.
- [ ] Fresh-clone test on a clean machine; write-up with renders; Discord registration; submit by Jan 9.

Same rules at the bottom: no reserved regions, one frozen method, crop-only inputs, every run logged.
