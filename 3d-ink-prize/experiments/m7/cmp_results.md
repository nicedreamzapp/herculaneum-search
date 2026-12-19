# scale test (argus-v3, sheets zoomed 1.18x before reading), 20 PHerc0841 cubes with the most test points (2026-12-16)

Same cubes, points, scroll centre and scorer (PR #2877 band max) as the snap test. base = plain incrop from the full run; snap = incrop+snap; m7_m7 = m7 band + atlas normals; m7_avg = mean(m7, atlas) band + atlas normals.

| Version | Points | Ink AUC (pooled) | Per-cube mean | On sheet (0 vox) | 1 vox off | 2-4 off | Missed |
|---|---|---|---|---|---|---|---|
| base | 16111 | 0.7827 | 0.7363 | 49% | 16% | 26% | 9% |
| recto | 16111 | 0.7954 | 0.7023 | 86% | 4% | 9% | 1% |
| snap | 16111 | 0.766 | 0.7222 | 48% | 16% | 28% | 9% |
| m7_avg35argus118snow | 16111 | 0.8742 | 0.7801 | 52% | 13% | 25% | 10% |

Cubes where recto scored higher than base: 9 of 14
Cubes where snap scored higher than base: 5 of 14
Cubes where m7_avg35argus118snow scored higher than base: 11 of 14
