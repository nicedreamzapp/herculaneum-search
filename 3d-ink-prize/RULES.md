# 3D Ink Detection Prize — rules we build against

Source: https://scrollprize.org/prizes#3d-ink-detection-prize and the Dec 6 2026 post
https://scrollprize.substack.com/p/ink-in-3d-a-150k-prize-for-the-holiday (rules clarified in villa PR #2912).
Checked 2026-12-16. Quotes are exact; anything marked (our read) is interpretation.

- **Prize:** $150,000, "the best model that finds ink directly in the 3D CT volume, with no segmentation."
- **Deadline:** January 10th, 2027 (11:59pm Pacific). We aim to submit on Jan 9.
- **Win condition:** "detect legible text in at least 5 of the reserved scroll regions", "in each revealing at least ten
  consecutive letters on a single line or across two consecutive lines." The award goes to "the method that recovers the
  most total readable text". "Complete words, sentences and columns carry more weight than isolated characters." They
  "strongly favour ink that is well localised to a single sheet."
- **Reserved (never train, tune, distil, pseudo-label or pick settings on):** "the highest-z third of each 8–9 µm scroll
  volume listed under the 2027 Grand Prize … plus any other scan, at any resolution, covering the same physical region."
  "All other data, from any scroll, at any resolution, is fair game."
  (our read) So the LOWER two-thirds of the 13 GP scans are legal training and validation data, from the same scans the
  judges use. That is our best validation source. We also never run inference on reserved regions ourselves, since looking
  at those outputs and then changing settings would be tuning on them.
- **Inference input:** one crop of at most 2.5 mm per side (256³ at 9 µm). "Inference must not depend on a segmentation, mesh
  or any information from outside the crop", with two exceptions: an umbilicus file (the scroll centre per z-slice), and
  "simple blending of overlapping predictions from adjacent crops". "You may predict intermediate quantities (e.g. surfaces or
  fibers) from the same crop." "The 2.5 mm limit applies only during inference: you may train on larger patches."
- **Same method everywhere:** "Your method, including any model weights and settings, must be applied unchanged to every
  evaluation scroll." No per-scroll tuning.
- **Allowed despite having seen reserved data:** DINOVOL checkpoints and ATLAS-15k (patches outside the reserved regions).
  Also named as allowed: reader-v3, reader-v4, ink_9um, m7 surface model.
  "Teachers, initialisations and components trained on the reserved regions are off-limits, apart from our DINOVOL checkpoints."
- **Submit:** "code, model weights, a script that runs inference on a whole volume or on a z-range of one (z-ROI)", plus a
  write-up. "List every volume and region used in training, with coordinates". Optionally a preferred slab thickness around the recto.
  Code, weights and training data must be public under an open license by the deadline (CC BY-NC 4.0 is accepted).
  Submit through the Google Form linked on the prize page. We must be registered on the Vesuvius Discord.

## The 13 evaluation scans (top third of each is reserved)

| Scroll | Volume ID |
|---|---|
| PHerc0125 | 20250821151825 (also its newer scan 20261202110721: same physical region, also reserved) |
| PHerc0191 | 20250821151635 |
| PHerc0211 | 20250821151803 |
| PHerc0257 | 20250821151750 |
| PHerc0268 | 20251110183117 |
| PHerc0358 | 20250821151737 |
| PHerc0800 | 20250521135224 |
| PHerc0813 | 20250821151723 |
| PHerc0826 | 20250821151701 |
| PHerc1203 | 20250820131727 |
| PHerc1218 | 20250521120456 |
| PHerc1447 | 20250521151220 |
| PHerc1545 | 20250821151648 |
