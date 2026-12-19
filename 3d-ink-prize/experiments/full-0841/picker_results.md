# Picker test on saved full-0841 predictions (2026-12-16)

Rules fixed before scoring; same scorer as the full run (PR #2877 points, band max, Hann blending).

| Rule | Blended AUC | Per-crop mean | Worst crop | Crops < 0.5 |
|---|---|---|---|---|
| incrop | 0.7753 | 0.7562 | 0.3003 | 3 of 27 |
| recto | 0.7676 | 0.6788 | 0.0378 | 5 of 27 |
| mean | 0.7786 | 0.7325 | 0.2195 | 5 of 27 |
| rank_mean | 0.7299 | 0.7257 | 0.2835 | 6 of 27 |
| pick_confident | 0.7513 | 0.7591 | 0.3002 | 3 of 27 |
| pick_contrast | 0.7326 | 0.7227 | 0.0378 | 3 of 27 |
| oracle | 0.7821 | 0.8076 | 0.53 | 0 of 27 |

Picks per rule (all crops): {"pick_confident": {"incrop": 81, "recto": 13}, "pick_contrast": {"incrop": 17, "recto": 77}}
oracle uses the labels: a ceiling, not a method.
