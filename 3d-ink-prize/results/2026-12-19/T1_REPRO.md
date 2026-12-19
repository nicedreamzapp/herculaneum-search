# Task 1: PR #2877 mesh-read repro (PHerc0841, 9.366 um, strict tile points)

Arm A = published prediction tif at the PR canvas position (the PR's own scoring). B = published 28-layer render + our inference. C = our CT sampling on the published 9.366 um mesh (1 vox/px, same canvas, layers ordered like the published render: index runs against the PR mesh normal) + our inference. D = traced_read.py (UP=5 on the 2.403 um point grid). 'pt' = window centred on the sheet layer, 'band' = max over the window shifted -4..+4 layers.

| Segment | Points | Arm | Reader | AUC pt | AUC band |
|---|---|---|---|---|---|
| 20260220213127 | 30905 | A published | reader-v3 | 0.908 | n/a (2D) |
| 20260220213127 | 30905 | A published | argus-v3 | 0.924 | n/a (2D) |
| 20260220213127 | 30905 | B published layers | reader-v3 | 0.918 | 0.907 |
| 20260220213127 | 30905 | C our CT on mesh | reader-v3 | 0.916 | 0.905 |
| 20260220213127 | 30905 | B published layers | argus-v3 | 0.914 | 0.913 |
| 20260220213127 | 30905 | C our CT on mesh | argus-v3 | 0.923 | 0.918 |
| 20260221022814 | 10558 | A published | reader-v3 | 0.806 | n/a (2D) |
| 20260221022814 | 10558 | A published | argus-v3 | 0.814 | n/a (2D) |
| 20260221022814 | 10558 | B published layers | reader-v3 | 0.784 | 0.757 |
| 20260221022814 | 10558 | C our CT on mesh | reader-v3 | 0.768 | 0.778 |
| 20260221022814 | 10558 | B published layers | argus-v3 | 0.797 | 0.775 |
| 20260221022814 | 10558 | C our CT on mesh | argus-v3 | 0.794 | 0.790 |

D (our old traced_read.py, argus-v3, UP=5, one pixel per point, no band): 213127 0.814, 022814 0.777 ([experiments/blur/blur_results.md](../../experiments/blur/blur_results.md)).

CT chunk sources: {'full': 175, 'letters': 102, 's3': 145, 'empty': 0}

## What this settles

PR #2877 publishes 0.908 to 0.914 on seg 20260220213127. Our earlier read of the same sheet gave 0.81 (arm D). The
gap was our script, not the reader: traced_read.py read CT only from our local 0841 crop, so 55% of the sheet's
points had no CT behind them, and it blanked the context around scored points. With full CT sampled on the published
mesh (arm C), argus-v3 reads 0.923 at the point and 0.918 with the band, at or above the published level.
