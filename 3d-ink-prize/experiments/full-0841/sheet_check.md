# Sheet check: incrop's sheets vs the hand-traced sheet, PHerc0841 (2026-12-16)

| Group | Points (share) | Ink share | Ink AUC |
|---|---|---|---|
| all points | 25072 (100%) | 0.19 | 0.764 |
| **Where is incrop's sheet vs the real one** | | | |
| on the real sheet (0 voxels off) | 12950 (52%) | 0.21 | 0.805 |
| 1 voxel off | 3780 (15%) | 0.18 | 0.776 |
| 2-4 voxels off | 6355 (25%) | 0.18 | 0.729 |
| no sheet within 4 voxels (missed) | 1987 (8%) | 0.12 | 0.560 |
| **Distance to crop edge** | | | |
| edge < 16 voxels | 811 (3%) | 0.21 | 0.478 |
| edge 16-48 | 1820 (7%) | 0.05 | 0.671 |
| edge >= 48 | 22441 (90%) | 0.20 | 0.775 |
| **Sheets found along the normal, +-12 voxels (tight wraps = more)** | | | |
| 0 sheets | 120 (0%) | 0.03 | nan |
| 1 sheet | 5330 (21%) | 0.22 | 0.853 |
| 2 sheets | 11154 (44%) | 0.18 | 0.710 |
| 3+ sheets | 8468 (34%) | 0.20 | 0.760 |
| **Missed-sheet rate by edge distance** | | | |
| edge < 16: missed / 2-4 off | 811 | 0.10 missed | 0.25 off |
| edge 16-48: missed / 2-4 off | 1820 | 0.08 missed | 0.27 off |
| edge >= 48: missed / 2-4 off | 22441 | 0.08 missed | 0.25 off |

Per traced segment (worst ink AUC first): segment, points, missed share, on-sheet (<=1 vox) share, ink AUC
- 1: 599 pts, missed 0.12, on-sheet 0.73, AUC 0.523
- 0: 14009 pts, missed 0.06, on-sheet 0.68, AUC 0.736
- 2: 10464 pts, missed 0.10, on-sheet 0.65, AUC 0.797
