# ink3d vs the frozen research run, after the MPS fix (2026-12-19)

Two PHerc0841 cubes (z 14080-14336, y 3200-3584, x 3840-4096) on Apple MPS.

**Cause found.** Two runs of the same ink3d code differed on cube 14080_3328_3840 by 56 mask voxels (max 0.968).
Stage by stage repeats showed atlas, sheet split, ink read and splat are exact; the m7 nnU-Net forward on MPS is
sporadically wrong (the same window gave logits up to 0.54 apart, m7 probability up to 0.15 apart). None of the
12/18-19 code changes caused it. The per-z umbilicus centre is bit-identical to the old scalar centre for a constant
umbilicus, on CPU and MPS.

**Fix.** `pipeline._m7_forward`: on MPS each m7 window is run until two passes agree bit for bit (CPU and CUDA
unchanged). About 5 s more per crop.

**Result.** Three runs of the fixed code agree with each other and with an earlier good run to <= 3e-7 with identical
masks. Against the frozen research output:

| Cube | Sheets | Mask identical | Voxels differing | Max abs diff |
|---|---|---|---|---|
| 14080_3328_3840 | 33 / 33 | yes | 0 | 2.98e-7 |
| 14080_3200_3840 | 35 / 35 | no | 63 of about 5.4 million ink voxels | 0.834 |

Cube 14080_3200_3840 is the same in all six runs of the day, so the 63 voxels most likely come from a bad m7 pass in
the research run itself; that run cannot be repeated to prove it. The published scores were made before this fix,
so a few such voxels may be in them.
