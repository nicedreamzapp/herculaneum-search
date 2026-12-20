# Umbilicus estimate vs official files (level-0 voxels)

| Scroll | legal z read | official pts legal / reserved | legal mean / max | reserved mean / max |
|---|---|---|---|---|
| PHerc0125 | 840-13768 | 47 / 36 | 196 / 486 | 270 / 498 |
| PHerc0211 | 712-12872 | 67 / 20 | 342 / 757 | 1045 / 1260 |
| PHerc0358 | 456-9800 | 49 / 27 | 499 / 1159 | 1355 / 1628 |
| PHerc0800 | 72-16072 | 103 / 48 | 467 / 1211 | 1001 / 1474 |
| PHerc0813 | 1480-11208 | 92 / 49 | 839 / 1450 | 1140 / 2023 |
| PHerc0826 | 72-11208 | 31 / 18 | 487 / 892 | 724 / 1514 |
| PHerc1203 | 840-12616 | 84 / 47 | 143 / 494 | 677 / 1355 |
| PHerc1447 | 72-16072 | 6 / 3 | 504 / 1317 | 568 / 631 |
| ALL 8 | | 479 / 248 | 442 / 1450 | 878 / 2023 |

per-scroll mean of means: legal 435, reserved 848 voxels

Produced (no official file): PHerc0191 legal z 840-12616, PHerc0257 legal z 840-12488, PHerc0268 legal z 328-9800, PHerc1218 legal z 72-15432, PHerc1545 legal z 840-13896

Method: `ink3d umbilicus` (ink3d/src/ink3d/umbilicus.py), level 4 (16x) slices every 128 z, read only where the whole
slice lies below the reserved start. Official files: the organisers' bucket umbilicus files (7 scans) and the
recto-stos PHerc1447 config. Error = distance in the (y, x) plane at each official control point.

Baselines on the same slices: per-slice mask centroid with the same smoother: legal mean 491 (max 1,537), reserved mean
903 (max 2,081). Oracle that holds the official legal points' mean constant into the reserved range: reserved mean 993
(max 2,198). Per-scroll numbers: day2/engineering/umbilicus/baseline.py and oracle.py in the working tree.
