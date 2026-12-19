# Data manifest

Every volume and region we touch goes here with coordinates (the rules require it at submission).
Reserved z-ranges get filled from each volume's own metadata during setup; until then those scans are fully blocked.

## Blocked: reserved for judging (never train, tune or look at outputs)
| Scroll | Volume | z size | Reserved z (top third) | Status |
|---|---|---|---|---|
| PHerc0125 | 20250821151825 (9.362 um, 20840x8387x8387 zyx) | 20840 | z 13893 to 20839 (z >= 13893) | blocked from z 13893; newer scan 20261202110721 (z size 20976) blocked ENTIRELY until registration is verified |
| PHerc0191 | 20250821151635 (9.362 um, 18977x8387x8387 zyx) | 18977 | z 12651 to 18976 (z >= 12651) | blocked from z 12651 |
| PHerc0211 | 20250821151803 (9.362 um, 19416x7948x7948 zyx) | 19416 | z 12944 to 19415 (z >= 12944) | blocked from z 12944 |
| PHerc0257 | 20250821151750 (9.362 um, 18872x8388x8388 zyx) | 18872 | z 12581 to 18871 (z >= 12581) | blocked from z 12581 |
| PHerc0268 | 20251110183117 (8.64 um, 14833x12145x12145 zyx) | 14833 | z 9888 to 14832 (z >= 9888) | blocked from z 9888 |
| PHerc0358 | 20250821151737 (9.362 um, 14744x7783x7783 zyx) | 14744 | z 9829 to 14743 (z >= 9829) | blocked from z 9829 |
| PHerc0800 | 20250521135224 (8.64 um, 24298x9867x9867 zyx) | 24298 | z 16198 to 24297 (z >= 16198) | blocked from z 16198 |
| PHerc0813 | 20250821151723 (9.362 um, 16993x7947x7947 zyx) | 16993 | z 11328 to 16992 (z >= 11328) | blocked from z 11328 |
| PHerc0826 | 20250821151701 (9.362 um, 16920x8169x8169 zyx) | 16920 | z 11280 to 16919 (z >= 11280) | blocked from z 11280 |
| PHerc1203 | 20250820131727 (9.362 um, 18977x6844x6844 zyx) | 18977 | z 12651 to 18976 (z >= 12651) | blocked from z 12651; 2.403 um scan 20260319130212 (z size 15137) blocked ENTIRELY |
| PHerc1218 | 20250521120456 (8.64 um, 23247x7593x7593 zyx) | 23247 | z 15498 to 23246 (z >= 15498) | blocked from z 15498 |
| PHerc1447 | 20250521151220 (8.64 um, 24297x8343x8343 zyx) | 24297 | z 16198 to 24296 (z >= 16198) | blocked from z 16198 |
| PHerc1545 | 20250821151648 (9.362 um, 20961x7506x7506 zyx) | 20961 | z 13974 to 20960 (z >= 13974) | blocked from z 13974 |

Any other scan of these 13 scrolls (other resolution or beamline) gets the same physical cut, mapped by registration; until a
registration is verified, `verify_z_bounds.py` blocks every other or unknown scan of these scrolls entirely.
Filled 2026-12-16 from level-0 zarr metadata only (.zattrs + 0/.zarray, and zarr.json for the .vcd3d.zarr copies, which
have identical shapes). Axis order z,y,x confirmed in every multiscales block. Rule: reserved = z >= floor(2Z/3).
Cross-checked against incrop-3d-ink's reserved_bounds.json: all 13 agree. Guard: `verify_z_bounds.py` (this folder, and
~/vesuvius-3d-ink on the M5): `python3 verify_z_bounds.py check <volume|scroll|path> z0 z1 [--level L]`.

## Validation (choose settings here)
| Source | Use | License |
|---|---|---|
| PHerc0841 benchmark cubes (villa PR #2877) | main shared benchmark; 0841 is not a GP scroll | open data |
| PHerc0841 20250821151531 (9.366 um) 256^3 cubes, origins z,y,x: (13952,4096,3584) (14080,3968,3584) (14208,3968,3584) (14208,3200,3840) (14080,3200,3840) | 5-cube test 2026-12-16, scored on PR #2877 points; inference only | open data |
| Lower two-thirds of GP scans that have meshes/labels (e.g. PHerc1447 w058/w060, once confirmed below the top third) | matches judging scans | CC BY-NC |

## Held out (report only, never used to pick settings)
| Source | Use |
|---|---|
| A fixed set of lower-third GP patches picked on setup day, coordinates written here before any run | letter test, write-up renders |

## Training (fine-tune experiments only; the submitted pipeline contains no weights we trained)
Every segment we trained on, with scan coordinates and the reserved-range check, is listed in
[training/TRAIN_MANIFEST.md](training/TRAIN_MANIFEST.md). All are from PHerc0139, PHerc0814 and PHerc0500P2, none of
which is a judged scroll.

| Source | Notes | License |
|---|---|---|
| reader-v2-labels, 1.1 GB | used: PHerc0139 / 0814 / 0500P2 segments at 9.362 µm (TRAIN_MANIFEST.md) | MIT |
| ink_9um native 9 µm human labels | used: 5 PHerc0139 segments (TRAIN_MANIFEST.md) | see TRAIN_MANIFEST.md |
| stos 3D scribbles (hf buckets/scrollprize/datasets/stos), 308 MB | listed early as a candidate; not used for training | MIT |
| ATLAS-15k rev fabd0c5 | not trained on by us; atlas-mini-h-allowed (as released) was trained on it by its author | MIT |

## Our 11/20 triage scrolls
PHerc0841 (validation), 9B and 500P2 (both already in the stos training set), 343 (unused). None of them are in the GP 13.
