# Blind read and label offset check (PHerc0841 clean sheets + PHerc1447 w058 strip), 2026-12-19

## Blind read
Prediction-only images (argus-v3, z0=6, h-flip; 50-99.5 percentile stretch, 4 px smooth; no label anywhere) at
x0.5, x1 and x1.5 went to a separate reader who never saw the labels. Hint given: "ancient Greek, uppercase, may be
mirrored". Its reading was scored against the letters the human labels draw.

| Sheet | Letters in the label | Blind reading at those spots | Correct | Longest correct run |
|---|---|---|---|---|
| 0841 seg 213127 | M, (O cut by edge), Π, Ε, Ε, Κ? | Τ+Λ (M split in two), ?, **Π**, Ρ, Κ, Γ+Δ | 1 / 5 (Π) | 1 |
| 0841 seg 022814 | Κ (+ an unnamed edge stroke) | Γ | 0 / 1 | 0 |
| 1447 w058 strip | Α, Ν, Ε (+ edge stroke) | mirrored Ϲ, ?, Ο/? | 0 / 3 | 0 |

Total 1 of 9 letters, longest run 1. The reader's own confidence was 20-55 % on every letter.
Honest reading: when someone already knows the label, the shapes look like letters (M, Π, Ε on 213127). Without
the label, only Π comes through. The output isn't readable yet.

![prediction only, 213127](blind_read_213127_prediction_only.png)

## Offset check: is it us or the labels?
The shift is the peak of the masked cross-correlation between the prediction and the label (±30 px search).
cl-F1@6 is the mean over thresholds 0.3-0.8.

| Sheet | Prediction | Shift (dy, dx) px | cl-F1@6 raw → shifted |
|---|---|---|---|
| 213127 | ours argus-v3 | -4, +1 | 0.300 → 0.350 |
| 213127 | published argus-v3 (PR #2877 tif) | -5, +2 | 0.292 → 0.297 |
| 213127 | ours reader-v3 | -5, 0 | 0.222 → 0.264 |
| 213127 | published reader-v3 | -8, 0 | 0.263 → 0.321 |
| 022814 | ours argus-v3 | -15, -6 | 0.194 → 0.214 |
| 022814 | published argus-v3 | -19, -3 | 0.131 → 0.224 |
| 022814 | ours reader-v3 | -14, -7 | 0.147 → 0.218 |
| 022814 | published reader-v3 | -20, -5 | 0.148 → 0.250 |

Our read and the published read line up with each other at (0, 0). Both show the same offset against the label, so
the offset doesn't come from our sampling. Both use the same reader weights, so this can't tell the model apart from
the label/mesh. A fully independent model would be needed for that, and we didn't run one here.

Can a registration allowance be fair? We fit the shift on one half of 213127 and scored the other half. Fit on the
top half gives (0, +5) and lowers the bottom half's score from 0.342 to 0.300. Fit on the bottom half gives (-6, 0)
and raises the top half's score from 0.286 to 0.320. reader-v3 behaves the same way. The two sheets also want
different shifts. So the misfit is a local warp of about 5-20 px, not one rigid offset. A shift fit somewhere else
doesn't carry over, and we're not proposing a registration allowance. cl-F1@6 stays as it is.
