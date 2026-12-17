# Full PHerc0841 benchmark (219 incrop cubes), 2026-12-16, M5 MPS

Scorer: villa PR #2877 points (60,213), band max -4..+4 along the normal, Mann-Whitney AUC.
Unblended = each point read from the cube where it sits most centrally. Blended = Hann-weighted average
of every cube covering the point (allowed by the prize rules).

| Pipeline | Points covered | AUC unblended | AUC blended | Seg-mean blended | Per-cube mean (min..max, <0.5) |
|---|---|---|---|---|---|
| incrop | 25072/60213 | 0.7637 | 0.7753 | 0.6931 | 0.7562 (0.3003..0.9911, 3 cubes) |
| recto | 25072/60213 | 0.7424 | 0.7676 | 0.6365 | 0.6788 (0.0378..0.9753, 5 cubes) |
| incrop_m7avg | 25072/60213 | 0.7885 | 0.7811 | 0.6096 | 0.7546 (0.322..0.9997, 3 cubes) |
| incrop_m7avg35 | 25072/60213 | 0.818 | 0.8239 | 0.7207 | 0.7391 (0.199..0.9985, 4 cubes) |
| incrop_m7avg35argus | 25072/60213 | 0.8372 | 0.844 | 0.7587 | 0.7525 (0.3118..0.9975, 4 cubes) |
| incrop_m7avg35argus118 | 25072/60213 | 0.8464 | 0.8486 | 0.7815 | 0.7716 (0.3604..0.9968, 2 cubes) |

Published: incrop 0.86 (own strip benchmark), recto-stos 0.8117 (PR #2877, all points, A100).
