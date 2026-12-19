# Every attempt, in order

One line per attempt: date, the one thing that changed, the result, and whether it was kept. Unless noted, scores
use the villa PR #2877 scorer on PHerc0841 (Mann-Whitney AUC of the max over -4..+4 voxels along the labelled
normal). "20 cubes" is the fixed test set of the 20 cubes with the most test points (16,111 points, 14 cubes carry
scored points); results are pooled AUC / per-cube mean. "219 cubes" is the full benchmark, blended AUC.
Letter tests use the hand-traced kappa sheet (seg 022814, 10,558 points), AUC at the point.

Caution for readers: the 20-cube set was used both to choose settings and to report them, so 0.874 is a selected
number. The 219-cube 0.849 is the more honest one. See [REVIEW-2026-12-18.md](REVIEW-2026-12-18.md). Also, the 219-cube
0.849 is a pooled AUC on the 42% of benchmark points our cubes cover; it is not comparable with recto-stos's published
0.8117 (a 3-segment mean on all points). Our matching 3-segment mean is 0.7815 (see WRITEUP.md, Results).

| Date | Attempt (one change) | Result | Kept? | Files |
|---|---|---|---|---|
| 12/16 | First test, 5 cubes: incrop vs recto-stos vs stos | 0.773 / 0.692 / 0.605 | baseline only | [runs/2026-12-16-5cube-results.md](runs/2026-12-16-5cube-results.md) |
| 12/16 | incrop base on all 219 cubes (vs recto-stos, our run) | pooled 0.775 vs 0.768 (3-segment mean 0.693 vs 0.637) | baseline | [experiments/full-0841/results.md](experiments/full-0841/results.md) |
| 12/16 | Picker: choose incrop or recto-stos per crop | best in-crop rule 0.779; label oracle ceiling 0.782 | dropped | [experiments/full-0841/picker_results.md](experiments/full-0841/picker_results.md) |
| 12/16 | Sheet check vs hand-traced mesh | 52% on sheet, 15% 1 vox off, 25% 2-4 off, 8% missed; misses split evenly both sides | diagnosis | [experiments/full-0841/sheet_check.md](experiments/full-0841/sheet_check.md), [offset_check.md](experiments/full-0841/offset_check.md) |
| 12/16 | Snap sheets to the peak of the surface probability | 20 cubes 0.783 to 0.766 | dropped | [experiments/snap/snap_results.md](experiments/snap/snap_results.md) |
| 12/16 | m7 surface model alone | 20 cubes 0.795 / 0.743 | dropped | [experiments/m7/m7_results.md](experiments/m7/m7_results.md) |
| 12/16 | Average m7 + atlas sheets (m7 avg) | 20 cubes 0.816 / 0.741 (base 0.783 / 0.736); 219 cubes 0.781; missed sheets 9% to 18% | kept | same; [results_m7.md](experiments/full-0841/results_m7.md) |
| 12/16 | Sheet cutoff 0.5 to 0.35 | 20 cubes 0.838 / 0.706, missed back to 10%; 219 cubes 0.824 | kept | [band_results.md](experiments/m7/band_results.md), [results_m7_35.md](experiments/full-0841/results_m7_35.md) |
| 12/17 | Letter pictures from saved output | soft smudge where the kappa and mu are, no letter shape | diagnosis | [runs/](runs/) |
| 12/17 | argus-v3 reader instead of reader-v3 | 20 cubes 0.856 / 0.742; 219 cubes 0.844 | kept | [argus_results.md](experiments/m7/argus_results.md), [results_m7_35a.md](experiments/full-0841/results_m7_35a.md) |
| 12/17 | Reader on the hand-traced sheet itself (is our sheet the blur?) | kappa 0.765, same blob as ours; published mesh read of the kappa sheet is 0.830, so whether our sampling adds blur is still open | diagnosis | [experiments/blur/blur_results.md](experiments/blur/blur_results.md) |
| 12/17 | Zoom sheets 1.18x before reading (kappa: 0.777; 0.85x gave 0.779) | 20 cubes 0.874 / 0.780; 219 cubes **0.849** pooled (3-segment mean 0.7815, per-cube mean 0.772) | kept | [scale_results.md](experiments/m7/scale_results.md), [results_m7_35z.md](experiments/full-0841/results_m7_35z.md) |
| 12/17 | 3-reader ensemble (kappa) | 0.761 vs 0.765 | dropped | [res_ens.md](experiments/blur/res_ens.md) |
| 12/17 | reader-v4 / reader-v3 (kappa) | 0.732 / 0.740 vs 0.765 | dropped | [res_v4.md](experiments/blur/res_v4.md), [res_v3.md](experiments/blur/res_v3.md) |
| 12/17 | Output sharpening | no visible gain, cosmetic only | dropped | [archive/PLAN-sharp-reader.md](archive/PLAN-sharp-reader.md) |
| 12/17 | Target check: are fine-scan ink maps thinner than the 9 µm labels? | no, same round blobs; human labels are the only letter-shaped source | diagnosis | [training/targets_tools/TARGETS_README.md](training/targets_tools/TARGETS_README.md) |
| 12/17 | Label offset check | model-made targets sit 3-6 px off the ink, human labels at (0,0) | finding, published | [training/SHIFT_NOTE.md](training/SHIFT_NOTE.md) |
| 12/17 | Fine-tune 1, lr 5e-5 | held-out 0.749 vs 0.789, grainy checkerboard | stopped | [training/finetune_argus.py](training/finetune_argus.py) |
| 12/17 | Fine-tune 1 fixed (lr 1e-5, decoder upsampling frozen, shifted targets), step 750 | 20 cubes 0.860 / 0.795 | mixed | [ft_results.md](experiments/m7/ft_results.md) |
| 12/17-18 | Fine-tune 1 overnight snapshots, 20 cubes (base 0.8743 / 0.7801) | 2000 0.8595 / 0.8148; 3000 0.8632 / 0.8127; 4000 0.8686 / 0.8090; 5000 0.8622 / 0.8027; 6000 0.8646 / 0.8111; last 0.8650 / 0.8112 | dropped: pooled always lower, letters look the same | [s2000](experiments/m7/s2000_results.md) [s03000](experiments/m7/s03000_results.md) [s04000](experiments/m7/s04000_results.md) [s05000](experiments/m7/s05000_results.md) [s06000](experiments/m7/s06000_results.md) [slast](experiments/m7/slast_results.md), [pictures](experiments/m7/pages_s4000/) |
| 12/18 | Rescore with the packaged code | 20 cubes 0.8742 / 0.7801 (cached 0.8743) | confirms package | [snow_results.md](experiments/m7/snow_results.md) |
| 12/18 | Same 20 cubes, every method, one scorer | ours 0.874 / 0.780, recto-stos 0.795 / 0.702, incrop 0.783 / 0.736 | reference | [cmp_results.md](experiments/m7/cmp_results.md) |
| 12/18 | Single-sheet localisation | AUC at the exact point 0.798 vs recto-stos 0.621 vs incrop 0.655; ink peak within 1 voxel 48% vs 16% vs 34% | strength | [experiments/sheetcheck/sheet_compare.py](experiments/sheetcheck/sheet_compare.py) |
| 12/18 | NVIDIA match: everything fp32 (atlas bf16 autocast off, efficient attention, TF32 off) | before: corr 0.963 / 0.930; after: corr 0.999997, 99.9998% ink voxels identical, T4 about 74 s per crop | kept | [ink3d/](ink3d/) |
| 12/18 | Letter sweep on the kappa (one setting each) | base 1.18x 0.777, depth -2 0.786, avg -2/0/+2 0.768, +2 0.729, zoom 2x 0.706, zoom 3x 0.615, thin layers 0.756, thin + 2x 0.761, thick 0.686, combo 0.751; none readable | dropped (depth -2 too small to matter) | [experiments/blur/sweep/](experiments/blur/sweep/), [compare4.png](experiments/blur/sweep/compare4.png) |
| 12/18 | Letter test 1: same read on three sheets | PHerc0139 w047 0.890, 0841 seg 213127 0.814 on points where our local CT has data (45% of the sheet; 0.538 on all points), kappa 0.777; no crisp letters on any. Published mesh read of 213127 is 0.914: the 0.10 gap is open | diagnosis | [experiments/letters/test1_results.md](experiments/letters/test1_results.md) |
| 12/18 | Letter strip on 0841 seg 213127 (more CT, new crops) | coverage 45% to 66%, AUC 0.860; letter spacing and line bands faintly visible, no nameable letters | diagnosis | [experiments/letters/strip/](experiments/letters/strip/) |
| 12/18 | Retrain on thin, shifted targets (fine map >= 0.8), 9000 steps | step ~1650: strokes on held-out human letters (PHerc0139 w040, a held-out wrap of a training scroll, not a held-out scroll) visibly thinner and less merged; final numbers in the 12/19 letter test row | stopped at step 4950 | [training/](training/), [thin_check](training/figures/thin_check_step0_vs_step1650.png) |
| 12/19 | Thin-target retrain stopped at step 4950, snapshots 4000 and last put through the letter test | mean on 4 held-out sheets: AUC 0.869 / 0.883, centreline F1 0.149 / 0.146 (argus-v3 0.916 / 0.138, reader-v3 0.925 / 0.192) | dropped: worse than reader-v3, loses AUC | [results/2026-12-19/LETTER_TEST.md](results/2026-12-19/LETTER_TEST.md) |
| 12/19 | Letter test: 4 readers on 5 human-labelled sheets (PHerc0139 w035-w041, 0841 seg 213127), threshold fixed on w035 | reader-v3 best on every letter metric: centreline F1 0.192, clDice 0.869, worst-quartile letter F1 0.133 (argus-v3 0.138 / 0.846 / 0.091) | finding; no reader gives nameable letters | [results/2026-12-19/LETTER_TEST.md](results/2026-12-19/LETTER_TEST.md) |
| 12/19 | Fair repro of the published 0.914 mesh read (seg 213127) | our CT on the published mesh, argus-v3: 0.923 at the point, 0.918 band (published 0.908-0.914). The old 0.81 came from our script missing CT on 55% of points | gap closed: it was our bug | [results/2026-12-19/T1_REPRO.md](results/2026-12-19/T1_REPRO.md) |
| 12/19 | First judged scan: PHerc1447 w058 strip, legal region, 35 crops, zoom 1.0937 | argus-v3 0.827, reader-v3 0.840 on the same pixels; published incrop 0.811 and recto-stos 0.745 (whole strip, indicative); blobs, not readable letters | baseline | [results/2026-12-19/PHERC1447_STRIP.md](results/2026-12-19/PHERC1447_STRIP.md), [picture](results/2026-12-19/strip_w058_c500_1500_argus_vs_rv3_vs_label.png) |
| 12/19 | reader-v3 instead of argus-v3 in the full pipeline, 20 cubes | 0.8575 / 0.7523 vs argus-v3 0.8743 / 0.7801 (beats base 9 of 14 vs 11) | mixed: argus-v3 stays the default; reader-v3 wins only on letters and the 1447 strip | [results/2026-12-19/LETTER_TEST.md](results/2026-12-19/LETTER_TEST.md), [results/2026-12-19/PHERC1447_STRIP.md](results/2026-12-19/PHERC1447_STRIP.md) |
| 12/19 | m7 on Apple MPS found nondeterministic; ink3d now repeats each m7 window until two passes agree | fixed code: 3 runs agree to 3e-7; cube 14080_3328_3840 matches the research output to 3e-7, cube 14080_3200_3840 differs in 63 voxels (likely a bad pass in the research run) | kept | [results/2026-12-19/VERIFY_0841_FIXED.md](results/2026-12-19/VERIFY_0841_FIXED.md) |
| 12/19 | Preflight of the 13 judged scans (metadata and legal-only reads) | all uint8; 4 are 8.64 µm (zoom 1.0885); 5 have no public umbilicus; reserved third about 560-2,360 M5 hours per scan | kept, drove the ink3d fixes | [results/2026-12-19/PREFLIGHT.md](results/2026-12-19/PREFLIGHT.md) |

The submitted pipeline is the 0.849 line: m7 + atlas sheets, cutoff 0.35, argus-v3, zoom 1.18, no trained weights.
