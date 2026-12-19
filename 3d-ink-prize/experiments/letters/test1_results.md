# Test 1: same argus-v3 read (SCALE 1.18) on three sheets

| Sheet | Label | Pixels/points | AUC |
|---|---|---|---|
| PHerc0841 0841_022814_kappa (seg 2) | human (PR #2877) | 10558 points | 0.777 |
| PHerc0841 0841_213127 (seg 0) | human (PR #2877) | 30905 points | 0.538 |
| PHerc0139 w047 window y1152 x2560 640x1280 (layers 6-22, fwd; other order 0.599) | teacher map (model-made, resized 2.399->9.36 um) | 819200 px | 0.890 |

w047 (20260206000001) is NOT in data/train/reader-v2-labels/manifest.csv; same-date neighbours w042 (20260206000000) and w054 (20260206000002) ARE, so it is a same-scroll different-wrap holdout for argus-v3.
