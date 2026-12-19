# Searching the Herculaneum Scrolls

A narrated two-minute video and an interactive 3D page showing a search for ink on the carbonized Herculaneum scrolls, buried by Vesuvius in 79 AD.

**Watch and explore:** https://nicedreamzapp.github.io/herculaneum-search/

## What's here

- A 3D viewer of the scanned scroll surfaces with the ink predictions laid on top
- The candidate finds, each one shown next to how many ink models agreed on it
- The method and an honest disclaimer: these are candidate letters, not translations
- Shots marked "AI illustration" are artistic reconstructions, not scan data

## Now: competing for the 3D Ink Detection Prize

The Vesuvius Challenge opened a $150,000 prize for finding ink straight in the 3D CT scan, with no hand-traced surfaces, due January 10, 2027. We are entering it. Everything is in [`3d-ink-prize/`](3d-ink-prize/), all methods and code included:

- [`WRITEUP.md`](3d-ink-prize/WRITEUP.md): the main write-up (method, results, what did not help, how to run it)
- [`ATTEMPTS.md`](3d-ink-prize/ATTEMPTS.md): every attempt with its numbers, kept or dropped
- [`ink3d/`](3d-ink-prize/ink3d/): the inference package; [`experiments/`](3d-ink-prize/experiments/) and [`training/`](3d-ink-prize/training/): every experiment and training script with its results

- [`PLAN.md`](3d-ink-prize/PLAN.md): where the field stands, our approach, and the day-by-day plan to the deadline
- [`RULES.md`](3d-ink-prize/RULES.md): the prize rules we build against, quoted from the official page, with the 13 judged scans
- [`DATA_MANIFEST.md`](3d-ink-prize/DATA_MANIFEST.md): every scan and region we touch, and the blocked judging regions with exact z-ranges
- [`verify_z_bounds.py`](3d-ink-prize/verify_z_bounds.py): a guard every data loader calls, so nothing ever reads a judged region
- [`SUBMISSION_DRAFT.md`](3d-ink-prize/SUBMISSION_DRAFT.md): the README the final submission will ship with
- [`runs/`](3d-ink-prize/runs/): test results

**The approach:** pure 3D models are close to guessing at the judges' 9 µm resolution. The leading open methods find the papyrus sheet inside each crop, then read it with a 2D ink reader. Our work focuses on finding that sheet more accurately, averaging several readers on the same sheet, and judging ourselves on visible letters rather than a score.

**First test (December 16, 5 cubes of PHerc. 0841, one scorer for all, on an Apple Silicon Mac):**

| Method | Score (AUC, 0.5 = guessing) | Seconds per cube |
|---|---|---|
| incrop-3d-ink | 0.77 | 39 |
| vesuvius-3d-recto-stos | 0.69 | 20 |
| stos (official 3D baseline) | 0.60 | 17 |

Built on open work from the Vesuvius Challenge community: stos and DINOVOL (ScrollPrize/villa), incrop-3d-ink (Grudgeboy), vesuvius-3d-recto-stos (ericnyt), stos-9um-3d-ink (andreBurnt) and the reader models.

## Credits

Scan data and ink predictions come from the [Vesuvius Challenge](https://scrollprize.org) and are used under CC BY-NC 4.0. All credit for the scanning and the ink detection models goes to the Vesuvius Challenge team and its contributors.

Video, narration and page by Matt Macosko.

## License

The scan data and everything derived from it follow CC BY-NC 4.0 (non-commercial, with attribution). Code in `3d-ink-prize/` is MIT.
