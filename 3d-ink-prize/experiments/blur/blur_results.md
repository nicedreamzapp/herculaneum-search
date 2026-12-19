# Reader on the hand-traced sheet (blur diagnosis)

| Sheet | Points | AUC, normal + | AUC, normal - |
|---|---|---|---|
| 0 | 30905 | 0.381 | 0.545 |
| 2 | 10558 | 0.501 | 0.765 |

Note (added 12/18): the two columns are the two signs of the mesh normal. Sheet 0 is segment 213127: our local CT has
data at only 45.5% of its points, so its all-point AUCs here (0.381 / 0.545) are mostly scoring empty CT. On points with
CT the read scores 0.814 (../letters/test1_results.md). Sheet 2 is the kappa sheet 022814; the published mesh read is
0.830, ours 0.765 here, so the gap between our mesh read and the published one is still open.
