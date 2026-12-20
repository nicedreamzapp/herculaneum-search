"""Skip crops with no papyrus before reading them at full resolution, from a pyramid level 8x coarser.

The judged scans are masked: every voxel outside the scroll is exactly 0, and ink3d already skips an all-zero crop
without touching the GPU. Reading those crops at full resolution still costs I/O (about three quarters of the
stride-128 grid of a judged scan lies outside the scroll). Here one low-res slab per crop row is read instead, and a
crop is skipped only if every low-res voxel over the crop, widened by one low-res voxel on every side, is 0. A
low-res voxel summarises 8^3 full-res voxels, so a crop holding any piece of the scroll mask has a nonzero low-res
voxel in that widened footprint unless the mask touches it by a few isolated voxels (checked on the legal part of
judged scans: day2/engineering/lowres_check.py). Only voxels inside the requested region are read (low-res cells
that would reach past the region's far z end are not read; crops whose footprint is then not fully covered are kept).
"""
from __future__ import annotations

import numpy as np

REL, MARGIN, SIDE = 8, 1, 256


def pick_level(scan, rel=REL):
    for lv in scan.info.levels:
        if abs(lv.factor / scan.factor - rel) < 1e-6:
            return lv
    return None


def empty_crops(scan, todo, rel=REL, margin=MARGIN):
    """(set of crop origins to skip, one-line note)."""
    from .cli import open_volume

    lv = pick_level(scan, rel)
    if lv is None:
        return set(), f"low-res skip: no pyramid level {rel}x coarser than the one read; every crop is read in full"
    arr = open_volume(scan.info.root, lv.path)
    shp = tuple(int(v) for v in arr.shape)
    (z0b, z1b), (y0b, y1b), (x0b, x1b) = scan.box
    top = z1b // rel  # low-res z cells read must lie fully inside the region: s < top
    ys = sorted({o[1] for o in todo}); xs = sorted({o[2] for o in todo})
    ylo, yhi = max(min(ys) // rel - margin, 0), min(-(-(max(ys) + SIDE) // rel) + margin, shp[1])
    xlo, xhi = max(min(xs) // rel - margin, 0), min(-(-(max(xs) + SIDE) // rel) + margin, shp[2])
    skip, kept_edge = set(), 0
    for z in sorted({o[0] for o in todo}):
        need_lo, need_hi = z // rel - margin, -(-(z + SIDE) // rel) + margin
        lo, hi = max(need_lo, z0b // rel - margin, 0), min(need_hi, top, shp[0])
        covered = -(-(z + SIDE) // rel) <= top  # the crop's own cells are all readable
        if hi <= lo:
            continue
        slab = np.asarray(arr[lo:hi, ylo:yhi, xlo:xhi]) != 0
        for o in (o for o in todo if o[0] == z):
            a = slice(max(o[1] // rel - margin, ylo) - ylo, min(-(-(o[1] + SIDE) // rel) + margin, yhi) - ylo)
            b = slice(max(o[2] // rel - margin, xlo) - xlo, min(-(-(o[2] + SIDE) // rel) + margin, xhi) - xlo)
            if not slab[:, a, b].any():
                if covered:
                    skip.add(o)
                else:
                    kept_edge += 1
    note = (f"low-res skip (level {lv.path}, {rel}x coarser, margin {margin}): {len(skip)} of {len(todo)} crops hold "
            f"no scroll and are not read" + (f"; {kept_edge} edge crops kept (their cells reach past the region)"
                                             if kept_edge else ""))
    return skip, note
