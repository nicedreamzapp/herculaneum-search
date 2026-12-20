# Preflight of the 13 judged scans (day 1, 2026-12-19)

Made by our preflight script (the same checks as `ink3d preflight`) from bucket metadata plus legal-only reads (level-5 chunks and six level-0 128^3 blocks per scan, every chunk below the reserved start). Reserved ranges are counted from shape only. Crop counts: 256^3 crops on the stride-128 grid over the full y/x plane; 'in scroll' = the crop box touches a nonzero level-5 voxel (masked scans are 0 outside the scroll; empty crops are skipped in ~0 s). Runtime in the main table = in-scroll crops x 54 s (M5, MPS) or 74 s (T4), the code before the 12/19 speed changes; updated reserved-third runtimes are in the table below the totals. For the reserved third the in-scroll count reuses the top legal level-5 slab's footprint (an extrapolation; no reserved voxel was read).

| Scroll | Volume | dtype | voxel um | Z x Y x X | levels | legal z | reserved z | zoom now | legal crops (in scroll) | legal h M5 / T4 | reserved crops in scroll (est.) | reserved h M5 / T4 | nonzero p1/p50/p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0125 | 20250821151825 | uint8 | 9.362 | 20840 x 8387 x 8387 | 6 | 0-13892 | 13893-20839 | 1.1795 | 456300 (115591) | 1734 / 2376 | 54648 | 820 / 1123 | 31/127/184 |
| PHerc0191 | 20250821151635 | uint8 | 9.362 | 18977 x 8387 x 8387 | 6 | 0-12650 | 12651-18976 | 1.1795 | 414050 (124235) | 1864 / 2554 | 71550 | 1073 / 1471 | 24/118/255 |
| PHerc0211 | 20250821151803 | uint8 | 9.362 | 19416 x 7948 x 7948 | 6 | 0-12943 | 12944-19415 | 1.1795 | 388244 (86941) | 1304 / 1787 | 58350 | 875 / 1199 | 24/127/187 |
| PHerc0257 | 20250821151750 | uint8 | 9.362 | 18872 x 8388 x 8388 | 6 | 0-12580 | 12581-18871 | 1.1795 | 414050 (95097) | 1426 / 1955 | 50078 | 751 / 1029 | 28/109/173 |
| PHerc0268 | 20251110183117 | uint8 | 8.64 | 14833 x 12145 x 12145 | 6 | 0-9887 | 9888-14832 | 1.0885 | 680372 (261225) | 3918 / 5370 | 157434 | 2362 / 3236 | 40/106/180 |
| PHerc0358 | 20250821151737 | uint8 | 9.362 | 14744 x 7783 x 7783 | 6 | 0-9828 | 9829-14743 | 1.1795 | 273600 (85825) | 1287 / 1764 | 47697 | 715 / 980 | 20/101/191 |
| PHerc0800 | 20250521135224 | uint8 | 8.64 | 24298 x 9867 x 9867 | 6 | 0-16197 | 16198-24297 | 1.0885 | 747054 (236266) | 3544 / 4857 | 100674 | 1510 / 2069 | 32/105/168 |
| PHerc0813 | 20250821151723 | uint8 | 9.362 | 16993 x 7947 x 7947 | 6 | 0-11327 | 11328-16992 | 1.1795 | 338272 (96088) | 1441 / 1975 | 52580 | 789 / 1081 | 25/91/187 |
| PHerc0826 | 20250821151701 | uint8 | 9.362 | 16920 x 8169 x 8169 | 6 | 0-11279 | 11280-16919 | 1.1795 | 349272 (87686) | 1315 / 1802 | 43868 | 658 / 902 | 23/55/191 |
| PHerc1203 | 20250820131727 | uint8 | 9.362 | 18977 x 6844 x 6844 | 6 | 0-12650 | 12651-18976 | 1.1795 | 275282 (87231) | 1308 / 1793 | 44350 | 665 / 912 | 28/79/180 |
| PHerc1218 | 20250521120456 | uint8 | 8.64 | 23247 x 7593 x 7593 | 6 | 0-15497 | 15498-23246 | 1.0885 | 421201 (94911) | 1424 / 1951 | 37380 | 561 / 768 | 28/114/180 |
| PHerc1447 | 20250521151220 | uint8 | 8.64 | 24297 x 8343 x 8343 | 6 | 0-16197 | 16198-24296 | 1.0885 | 532350 (129886) | 1948 / 2670 | 63945 | 959 / 1314 | 38/125/178 |
| PHerc1545 | 20250821151648 | uint8 | 9.362 | 20961 x 7506 x 7506 | 6 | 0-13973 | 13974-20960 | 1.1795 | 366676 (93097) | 1396 / 1914 | 38124 | 572 / 784 | 22/111/185 |

PHerc0841 (frozen settings) nonzero p1/p50/p99: 17/90/182 (60 local chunks, z 13568-14720).

## Umbilicus files

| Scroll | File | z coverage | legal z slices outside it |
|---|---|---|---|
| PHerc0125 | bucket:PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json | 2140-20354 | 2140 |
| PHerc0191 | none found (bucket crawl + recto-stos configs) | - | all |
| PHerc0211 | bucket:PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json | 1702-18466 | 1702 |
| PHerc0257 | none found (bucket crawl + recto-stos configs) | - | all |
| PHerc0268 | none found (bucket crawl + recto-stos configs) | - | all |
| PHerc0358 | bucket:PHerc0358/representations/umbilicus/20250821151737-umbilicus-20260922235631.json | 1216-14064 | 1216 |
| PHerc0800 | bucket:PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json | 1728-23008 | 1728 |
| PHerc0813 | bucket:PHerc0813/representations/umbilicus/20250821151723-umbilicus-20260924033203.json | 1808-16864 | 1808 |
| PHerc0826 | bucket:PHerc0826/representations/umbilicus/20250821151701-umbilicus-20260808113303.json | 1941-16262 | 1941 |
| PHerc1203 | bucket:PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json | 1744-18688 | 1744 |
| PHerc1218 | none found (bucket crawl + recto-stos configs) | - | all |
| PHerc1447 | recto-stos repo: configs/umbilicus/PHerc1447__20250521151220.json | 1967.5-22351.5 | 1967 |
| PHerc1545 | none found (bucket crawl + recto-stos configs) | - | all |

## What the CLI does on each scan

| Scroll | Before today's fixes | Now |
|---|---|---|
| PHerc0125 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc0191 | no reserved guard: default whole-volume run reads the reserved third; no public umbilicus: user must make one | zoom 1.1795; refuses reserved z unless --i-am-the-judge |
| PHerc0211 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc0257 | no reserved guard: default whole-volume run reads the reserved third; no public umbilicus: user must make one | zoom 1.1795; refuses reserved z unless --i-am-the-judge |
| PHerc0268 | wrong zoom 1.18 (should be 1.0885); no reserved guard: default whole-volume run reads the reserved third; no public umbilicus: user must make one | zoom 1.0885; refuses reserved z unless --i-am-the-judge |
| PHerc0358 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc0800 | wrong zoom 1.18 (should be 1.0885); no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.0885; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc0813 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc0826 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc1203 | no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.1795; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc1218 | wrong zoom 1.18 (should be 1.0885); no reserved guard: default whole-volume run reads the reserved third; no public umbilicus: user must make one | zoom 1.0885; refuses reserved z unless --i-am-the-judge |
| PHerc1447 | wrong zoom 1.18 (should be 1.0885); no reserved guard: default whole-volume run reads the reserved third; umbilicus ends clamped silently | zoom 1.0885; refuses reserved z unless --i-am-the-judge; warns: umbilicus does not cover all legal z |
| PHerc1545 | no reserved guard: default whole-volume run reads the reserved third; no public umbilicus: user must make one | zoom 1.1795; refuses reserved z unless --i-am-the-judge |

Totals: legal in-scroll crops 1594079 (23911 h M5 / 32767 h T4); reserved in-scroll crops (est.) 820678 (12310 h M5 / 16869 h T4).

Zarr URLs:

- PHerc0125: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr
- PHerc0191: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr
- PHerc0211: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr
- PHerc0257: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr
- PHerc0268: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr
- PHerc0358: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr
- PHerc0800: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr
- PHerc0813: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr
- PHerc0826: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr
- PHerc1203: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr
- PHerc1218: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr
- PHerc1447: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
- PHerc1545: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr

## Reserved-third runtimes after the 12/19 speed changes

Per crop, measured on PHerc0841 (M5) and scaled for the A100: old code 56.3 s M5 / 30.7 s A100, new code 33.1 s M5 /
16.7 s A100. A100 = the measured T4 74 s per crop (old code, CUDA, one m7 pass per window) times 8.1/19.5, the FP32
peak ratio of T4 to A100 (TF32 is off in ink3d), applied to the per-stage M5 timings with m7 at one pass per window
(on MPS m7 runs two passes per window for repeatability). New code assumes the large-run atlas reuse rate (10.1 of 27
windows per crop, 8 GB cache); the output is unchanged (PHerc0841 max abs diff 3e-7).

fp16 columns (added 12/19, ink3d's new default on CUDA and MPS): M5 h = new x 18.5/33.1 (the 1.8x end-to-end speed-up
measured on the M5). A100 h fp16 is ESTIMATED, not measured on an A100 (or a T4 in fp16): the fp32 A100 estimate
times 0.23 to 0.54, assuming tensor cores speed up only the convolution/matmul share of model time (0.7 to 0.9) by a
realistic 3 to 8x. Under 200 A100 h: 13 of 13 at the optimistic end, 11 of 13 at the pessimistic end (PHerc0268, 0800
may stay over). Total 877 to 2,060 A100 h for all 13 reserved thirds.

| Scroll | reserved crops in scroll (est.) | M5 h old / new | A100 h old / new (est.) | M5 h fp16 | A100 h fp16 (est.) |
|---|---|---|---|---|---|
| PHerc0125 | 54648 | 855 / 502 | 467 / 254 | 281 | 58-137 |
| PHerc0191 | 71550 | 1119 / 658 | 611 / 333 | 368 | 77-180 |
| PHerc0211 | 58350 | 913 / 536 | 498 / 271 | 300 | 62-146 |
| PHerc0257 | 50078 | 783 / 460 | 428 / 233 | 257 | 54-126 |
| PHerc0268 | 157434 | 2462 / 1448 | 1344 / 732 | 809 | 168-395 |
| PHerc0358 | 47697 | 746 / 439 | 407 / 222 | 245 | 51-120 |
| PHerc0800 | 100674 | 1574 / 926 | 860 / 468 | 518 | 108-253 |
| PHerc0813 | 52580 | 822 / 483 | 449 / 245 | 270 | 56-132 |
| PHerc0826 | 43868 | 686 / 403 | 375 / 204 | 225 | 47-110 |
| PHerc1203 | 44350 | 694 / 408 | 379 / 206 | 228 | 47-111 |
| PHerc1218 | 37380 | 585 / 344 | 319 / 174 | 192 | 40-94 |
| PHerc1447 | 63945 | 1000 / 588 | 546 / 297 | 329 | 68-160 |
| PHerc1545 | 38124 | 596 / 351 | 326 / 177 | 196 | 41-96 |
