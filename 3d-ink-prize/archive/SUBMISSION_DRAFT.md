> Superseded by WRITEUP.md

# In-crop sheet reading for 3D ink detection

Submission for the Vesuvius Challenge 3D Ink Detection Prize. (Draft: every number below is filled from the frozen run.)

## What it does
Given one raw CT crop of at most 256³ voxels (2.3 mm at 9 µm) and the scroll's umbilicus file, the method:
1. Finds the papyrus sheets inside the crop by fusing structure-tensor normals, a surface model and winding direction from the umbilicus.
2. Flattens each sheet and reads it with several 2D ink readers, averaging their outputs.
3. Writes ink back into 3D on that sheet only, so it doesn't bleed into the next wrap.
4. Blends overlapping crops with a Hann window.

It uses nothing from outside the crop except the umbilicus, and the same weights and settings run on every scroll.

## Run it
```
pip install -e .
ink3d predict --volume <zarr url or path> --umbilicus <file> [--z-start N --z-end M] --out ink.zarr
```
Preferred render: a slab of TBD voxels around the recto.

## Results (frozen, single pass)
| Benchmark | Ours | recto-stos | incrop | stos |
|---|---|---|---|---|
| PHerc0841 (PR #2877 cubes) | TBD | TBD | TBD | TBD |
| PHerc1447 lower-third labels | TBD | TBD | TBD | TBD |
| Consecutive letters seen, held-out patches | TBD | TBD | TBD | TBD |

## Rule compliance
- Training/validation data and coordinates: DATA_MANIFEST.md. Nothing comes from the top third of the 13 GP scans or any
  scan of that region; `verify_z_bounds.py` enforces this in every loader.
- Components used and why they're allowed: DINOVOL (explicit exception), reader-v3/v4, ink_9um and m7 (named as allowed),
  stos (official baseline).

## Credits and license
Builds on stos (ScrollPrize/villa), vesuvius-3d-recto-stos (ericnyt), incrop-3d-ink (Grudgeboy), Lift9 (andreBurnt) and
the reader models. MIT. Data per its own licenses (see DATA_MANIFEST.md).
