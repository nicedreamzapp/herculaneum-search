# 5-cube PHerc0841 test, 2026-12-16 (M5, Apple Silicon, 128 GB)

Scorer (one for all): villa PR #2877 PHerc0841 9.366 um query set (organiser labels, strict supervision AND validation points, band max over -4..+4 voxels along the mesh normal, Mann-Whitney AUC), built with recto-stos's exact port (asserts 60,213 points and the PR's ink fractions). Only points whose whole band lies inside the cube are scored. Each cube is predicted alone (no neighbour blending), so every pipeline gets the same handicap at cube edges.

Volume: https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr (PHerc0841, not a GP scroll; checked by verify_z_bounds.check).

Cubes (z, y, x origin, 256^3): (13952, 4096, 3584); (14080, 3968, 3584); (14208, 3968, 3584); (14208, 3200, 3840); (14080, 3200, 3840)

Selection: incrop origins_PHerc0841.json cubes ranked by PR#2877 strict points with full +-4 band inside the cube; ink fraction 0.15-0.60; no two cubes overlapping >50% per axis. Note: cubes 1-3 overlap 50% in z.

## Summary

| Pipeline | Device | s/cube | Mean AUC (5 cubes) | AUC all points pooled | Peak memory | Published |
|---|---|---|---|---|---|---|
| incrop | MPS (fp32; its autocast is CUDA-only) | 39.0 | **0.7733** | 0.7934 | 12.8 GB footprint, 1.8 GB RSS | 0.86 (its own 0841 strip benchmark, different points/scorer; RTX 5070 Ti) |
| recto | MPS (fp32; flip TTA forced on to match CUDA default) | 20.3 | **0.6924** | 0.7068 | 41.7 GB footprint (31.1 GB MPS driver), 7.7 GB RSS | 0.8117 (PR #2877 exact, all 60,213 pts, 163 blended crops, A100 bf16) |
| stos | CPU (MPS fails: float64 tensor; MPS_FALLBACK does not help) | 17.0 | **0.6047** | 0.626 | 9.4 GB | 0.546 (PR #2877 band max, 9.366 um) |

## Per cube (band-max AUC; at-point AUC in brackets)

| Cube | Points | Ink frac | incrop | recto | stos |
|---|---|---|---|---|---|
| (13952, 4096, 3584) | 3168 | 0.202 | 0.8987 (0.6948) | 0.966 (0.4825) | 0.7475 (0.6778) |
| (14080, 3968, 3584) | 3164 | 0.445 | 0.85 (0.7123) | 0.6921 (0.5922) | 0.4796 (0.4726) |
| (14208, 3968, 3584) | 3011 | 0.236 | 0.6374 (0.6247) | 0.3506 (0.2163) | 0.5112 (0.492) |
| (14208, 3200, 3840) | 2967 | 0.519 | 0.8058 (0.6306) | 0.7987 (0.7772) | 0.6815 (0.6663) |
| (14080, 3200, 3840) | 2967 | 0.29 | 0.6748 (0.5757) | 0.6545 (0.5303) | 0.6037 (0.5857) |

## Ports and settings
- recto-stos: bridge + argus-v3, foliation step 4.0, axes auto, depth offset 0, NMS 1.5 (its 0.81 config). MPS port: 2 lines, `.numpy()` -> `.cpu().numpy()` on a smoothed CT tensor (recto_mps_port.diff). MPS vs CPU on cube (14208,3968,3584): corr 1.0000, max diff 4e-5.
- incrop: unmodified method; added `mps` to `--device` choices (incrop_mps_port.diff). Umbilicus passed as one centre_yx from recto-stos's 0841 umbilicus at the cubes' mean z (umbilicus_incrop.json). villa at f182f60 as its README pins.
- stos: villa `infer_bbox` on the 256^3 crop only (zeros outside), teacher weights, step = view_side/2 (CLI default), fp32.
- Environment: uv venv, Python 3.14.5 (villa's vesuvius package requires 3.14), torch 2.15.0, vc_reader built from villa source with Homebrew boost/blosc/blosc2/concurrentqueue.

Files: probs/<pipeline>/*.npy (256^3 float32), incrop_out/, scores.json, cubes.json, points.npz, timing/, *_best_cube.png.
