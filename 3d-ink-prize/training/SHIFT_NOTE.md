# Target shift (Task A, 12/17/2026)

Check: argus-v3 (CPU, 384 tiles, layers 6..22) on 4 ink-dense 1024 px windows per segment vs the label, normalised
cross-correlation over shifts -16..16 px (tool: data/sharp/tools/shift_vs_volume.py, results data/sharp/shift/*.json).

- Human native9 labels (w035 w039 w040 w041): best shift (0,0) on all 4, corr ~0.90.
- 2.4 um map on the w040 canvas: best (-4,-4).
- Our targets on 9 train segments: best shifts (dy,dx) 0139 w043 (-5,-9), w045 (-4,-6), w031 (-1,-6), w026 (-3,-5);
  0814 182632 (-6,-6), 204843 (-6,-5), 161630 (-6,-5); 0500P2 00130 (-1,-4), 00612 (0,-1, weak), front (-6,-8).
  dx < 0 on 9/9, dy < 0 on 8/9. Per-window spread is wide (dy 0..-11, dx -1..-12), so it is not a perfect constant.
- Plain intensity contrast of layers 12..16 gave corr ~0.01: too weak to decide anything.

Read (mine): the targets sit ~3-6 px down and ~4-8 px right of where the volume shows ink; the human labels are on the
volume. Caveat: argus-v3 saw these segments in its own training, so it is not fully independent; but it fits the human
labels at (0,0) and cannot fit the reader-v2/target labels without moving them, which points at the targets.

Fix: target_shift.npy, mask_soft_shift.npy, mask_shift.npy (train + held_out) = originals moved by the per-scroll
median: PHerc0139 (-3,-6), PHerc0814 (-6,-5), PHerc0500P2 (-1,-4) (negative = up / left). Originals untouched.
Check after: 0814 204843 shifted target vs argus best = (0,0), corr 0.580 -> 0.596.
Writer: data/targets/tools/write_shifted.py.
