"""Estimate a scroll's umbilicus (centre y, x per z) from low-resolution slices of the LEGAL part of a scan only.

Reads only whole z-slices of a low pyramid level that lie entirely below the reserved start of a judged scan
(level-k slice s covers level-0 z [s*f, (s+1)*f); it is read only if (s+1)*f <= reserved_z0). For the uncompressed
zarr v2 levels of the open-data scans a slice is fetched with byte-range reads, so no byte of any reserved voxel is
ever downloaded; compressed chunks are decoded only when the whole chunk lies below the reserved start.
The centre over the reserved z range is extrapolated from the legal fit, never read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import volume as V

# ---------------------------------------------------------------- legal slice reader


class SliceReader:
    """z-slices of one level of a zarr v2 array (local folder or http(s)/s3 URL)."""

    def __init__(self, root: str, level_path: str, factor: float, reserved_z0: int | None, threads: int = 16):
        self.base = f"{V._https(str(root)).rstrip('/')}/{level_path}" if V._is_url(root) else str(Path(root) / level_path)
        self.url = V._is_url(root)
        a = V.read_json(V._https(str(root)) if self.url else str(root), f"{level_path}/.zarray")
        if not a:
            raise SystemExit(f"{self.base}: umbilicus estimation needs a zarr v2 array (.zarray not found)")
        self.shape = tuple(a["shape"])
        self.chunks = tuple(a["chunks"])
        self.dtype = np.dtype(a["dtype"])
        self.sep = a.get("dimension_separator", ".")
        self.raw = a.get("compressor") is None and not a.get("filters") and a.get("order", "C") == "C"
        self.codec = None
        if not self.raw:
            import numcodecs

            self.codec = numcodecs.get_codec(a["compressor"]) if a.get("compressor") else None
            self.filters = [numcodecs.get_codec(f) for f in (a.get("filters") or [])]
            self.order = a.get("order", "C")
        self.fill = a.get("fill_value") or 0
        self.factor = float(factor)
        self.r0 = reserved_z0
        self.threads = threads
        self.bytes_read = 0

    def legal(self, s: int) -> bool:
        if self.r0 is None:
            return 0 <= s < self.shape[0]
        if self.raw:
            return 0 <= s and (s + 1) * self.factor <= self.r0
        cz = s // self.chunks[0]  # a compressed chunk is decoded whole: the whole chunk must be legal
        return 0 <= s and min((cz + 1) * self.chunks[0], self.shape[0]) * self.factor <= self.r0

    def _get(self, key: str, start: int | None = None, length: int | None = None):
        if self.url:
            req = urllib.request.Request(f"{self.base}/{key}")
            if start is not None:
                req.add_header("Range", f"bytes={start}-{start + length - 1}")
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        b = r.read()
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404):
                        return None
                    if attempt == 3:
                        raise
                except Exception:
                    if attempt == 3:
                        raise
        else:
            p = Path(self.base) / key
            if not p.is_file():
                return None
            with open(p, "rb") as fh:
                if start is not None:
                    fh.seek(start)
                    b = fh.read(length)
                else:
                    b = fh.read()
        self.bytes_read += len(b)
        return b

    def _tile(self, s: int, cy: int, cx: int):
        c0, c1, c2 = self.chunks
        key = self.sep.join(str(v) for v in (s // c0, cy, cx))
        plane = c1 * c2 * self.dtype.itemsize
        if self.raw:
            b = self._get(key, (s % c0) * plane, plane)
            if b is None or len(b) < plane:
                return np.full((c1, c2), self.fill, self.dtype)
            return np.frombuffer(b, self.dtype).reshape(c1, c2)
        b = self._get(key)
        if b is None:
            return np.full((c1, c2), self.fill, self.dtype)
        if self.codec is not None:
            b = self.codec.decode(b)
        for f in reversed(self.filters):
            b = f.decode(b)
        arr = np.frombuffer(b, self.dtype).reshape(self.chunks, order=self.order)
        return arr[s % c0]

    def slice(self, s: int) -> np.ndarray:
        if not self.legal(s):
            raise RuntimeError(f"refused: slice {s} (level-0 z [{s * self.factor:.0f}, {(s + 1) * self.factor:.0f})) "
                               f"is not entirely below the reserved start {self.r0}")
        _, c1, c2 = self.chunks
        ny, nx = -(-self.shape[1] // c1), -(-self.shape[2] // c2)
        out = np.zeros((ny * c1, nx * c2), self.dtype)
        jobs = [(cy, cx) for cy in range(ny) for cx in range(nx)]
        with ThreadPoolExecutor(self.threads) as ex:
            for (cy, cx), t in zip(jobs, ex.map(lambda j: self._tile(s, *j), jobs)):
                out[cy * c1:(cy + 1) * c1, cx * c2:(cx + 1) * c2] = t
        return out[:self.shape[1], :self.shape[2]]


def read_slices(reader: SliceReader, slices, cache_dir: Path | None = None, tag: str = ""):
    """{slice index: 2D array}; skips (never reads) illegal slices."""
    out = {}
    for s in slices:
        s = int(s)
        if not reader.legal(s):
            continue
        f = cache_dir / f"{tag}_{s}.npy" if cache_dir else None
        if f is not None and f.is_file():
            out[s] = np.load(f)
            continue
        a = reader.slice(s)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, a)
        out[s] = a
    return out


# ---------------------------------------------------------------- per-slice centre: radial-alignment ("vortex") score

# Method (validated 2026-12-19 on the 8 judged scans that have organiser umbilicus files, see
# results/2026-12-19/umbilicus/VALIDATION.md): around the umbilicus the papyrus wraps, so sheet normals point at the centre
# from every direction. For each pixel c we score how radial the sheet normals are in an annulus around c
# (structure-tensor orientation, coherence weighted). Scores are averaged over +-WIN_Z level-0 voxels in z, a mild prior
# keeps the pick near the papyrus mass, the per-slice picks are smoothed with a robust Gaussian smoother in z, and the
# curve is extrapolated outside the read z range by decaying from the last smoothed value to the mean centre.

REF_FACTOR = 16          # tuned at pyramid level 4 (16x)
R1, R2 = 6, 40           # annulus radii in level-4 pixels (96-640 level-0 voxels)
WIN_Z = 300              # z window (level-0 voxels) for averaging the score maps
PRIOR = 1.0              # penalty per (distance to mask centroid / mask radius)^2
SMOOTH_Z = 500           # Gaussian smoother sigma in z (level-0 voxels)
DECAY_Z = 2000           # extrapolation: decay length toward the mean centre (level-0 voxels)


def _mask(im):
    from scipy import ndimage as ndi

    m = ndi.binary_fill_holes(ndi.binary_opening(im > 0, iterations=2))
    return m


def score_map(im, r1, r2, sg=1.0, st=3.0):
    """Radial-alignment score in [-1, 1] per pixel (1 = every sheet normal in the annulus points at the pixel)."""
    from numpy.fft import fft2, ifft2
    from scipy import ndimage as ndi

    m = _mask(im)
    dt = ndi.distance_transform_edt(m)
    g = ndi.gaussian_filter(im.astype(float), sg)
    gy, gx = ndi.sobel(g, 0), ndi.sobel(g, 1)
    jyy, jxx, jxy = (ndi.gaussian_filter(a, st) for a in (gy * gy, gx * gx, gx * gy))
    tr = jyy + jxx
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = d / (tr + 1e-9)
    w = coh * (dt > 3)
    field = w * (jxx - jyy + 2j * jxy) / (d + 1e-9)  # coherence * exp(2i * normal angle)
    h, wd = im.shape
    p = (h + 2 * r2 + 1, wd + 2 * r2 + 1)
    yy, xx = np.mgrid[-r2:r2 + 1, -r2:r2 + 1]
    r = np.hypot(yy, xx)
    ring = ((r >= r1) & (r <= r2)) / np.maximum(r, 1)  # 1/r: every radius counts the same
    kern = np.zeros(p, complex)
    kern[:2 * r2 + 1, :2 * r2 + 1] = (ring * np.exp(-2j * np.arctan2(yy, xx)))[::-1, ::-1]
    kw = np.zeros(p)
    kw[:2 * r2 + 1, :2 * r2 + 1] = ring
    fp = np.zeros(p, complex)
    fp[:h, :wd] = field
    wp = np.zeros(p)
    wp[:h, :wd] = w
    s = np.real(ifft2(fft2(fp) * fft2(kern)))[r2:r2 + h, r2:r2 + wd]
    n = np.real(ifft2(fft2(wp) * fft2(kw)))[r2:r2 + h, r2:r2 + wd]
    s = s / (n + 1e-6 * max(n.max(), 1e-9))
    s[~m] = -1
    return s.astype(np.float32), m


def track(zs, maps, masks, win_z=WIN_Z, prior=PRIOR):
    """Per-slice centre (y, x) in the slice's pixels from z-averaged score maps."""
    zs = np.asarray(zs, float)
    S, M = np.stack(maps), np.stack(masks)
    yy, xx = np.mgrid[:S.shape[1], :S.shape[2]]
    out = []
    for i in range(len(zs)):
        sel = np.abs(zs - zs[i]) <= win_z
        a = np.where(M[sel], S[sel], 0).mean(0)
        mm = M[sel].mean(0)
        cy, cx = (mm * yy).sum() / mm.sum(), (mm * xx).sum() / mm.sum()
        rad = np.sqrt(mm.sum() / np.pi)
        t = np.where(mm > 0.5, a - prior * ((yy - cy) ** 2 + (xx - cx) ** 2) / rad ** 2, -9)
        out.append(np.unravel_index(np.argmax(t), t.shape))
    return np.asarray(out, float)


def _smooth(z, v, zq, sigma, iters=4, c=2.5):
    """Robust (biweight IRLS) Gaussian-kernel smoother; returns values at zq and the final point weights."""
    w = np.ones_like(v)
    for _ in range(iters):
        k = np.exp(-0.5 * ((z[None] - z[:, None]) / sigma) ** 2) * w[None]
        r = v - (k * v[None]).sum(1) / k.sum(1)
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = np.abs(r) / (c * s)
        w = np.where(u < 1, (1 - u ** 2) ** 2, 1e-3)
    k = np.exp(-0.5 * ((zq[:, None] - z[None]) / sigma) ** 2) * w[None]
    return (k * v[None]).sum(1) / k.sum(1), w


def curve(z, y, x, zq, sigma=SMOOTH_Z, decay=DECAY_Z):
    """Smoothed centre at zq; outside [z.min(), z.max()] it decays from the end value to the mean centre."""
    z, y, x, zq = (np.asarray(a, float) for a in (z, y, x, zq))
    lo, hi = z.min(), z.max()
    py, wy = _smooth(z, y, np.clip(zq, lo, hi), sigma)
    px, wx = _smooth(z, x, np.clip(zq, lo, hi), sigma)
    w = np.minimum(wy, wx)
    my, mx = (w * y).sum() / w.sum(), (w * x).sum() / w.sum()
    d = np.where(zq > hi, zq - hi, np.where(zq < lo, lo - zq, 0.0))
    a = 1 - np.exp(-d / decay)
    return (1 - a) * py + a * my, (1 - a) * px + a * mx, (my, mx)


# ---------------------------------------------------------------- estimate


def _pick_level(info, level):
    if level != "auto":
        lv = next((l for l in info.levels if l.path == str(level)), None)
        if lv is None:
            raise SystemExit(f"level {level} not in {[l.path for l in info.levels]}")
        return lv
    return min(info.levels, key=lambda l: abs(np.log2(l.factor / REF_FACTOR)))


def estimate(volume, level="auto", step=128, out=None, cache_dir=None, verbose=True) -> dict:
    """Umbilicus control points (level-0 voxels) over the full z range of `volume`, read from legal slices only."""
    volume = str(volume).rstrip("/")
    info = V.describe(volume)
    shape0 = info.levels[0].shape
    kind, vid, e = V.identify(volume, shape0)
    if kind == "blocked":
        raise SystemExit(f"refused: {e}")
    r0 = int(e[4]) if kind == "reserved" else None
    Z = int(shape0[0])
    lv = _pick_level(info, level)
    f = float(lv.factor)
    rd = SliceReader(info.root, lv.path, f, r0)
    k = REF_FACTOR / f
    r1, r2 = max(2, int(round(R1 * k))), max(4, int(round(R2 * k)))
    want = sorted({int(z // f) for z in range(int(step // 2), Z, int(step))})
    legal = [s for s in want if rd.legal(s)]
    if verbose:
        print(f"umbilicus: {volume.rsplit('/', 1)[-1]} level {lv.path} (x{f:g}), {len(legal)} legal slices of "
              f"{len(want)} sampled" + (f", reserved z >= {r0} not read" if r0 is not None else ""), flush=True)
    tag = f"{vid or Path(volume).name}_L{lv.path}"
    zs, maps, masks = [], [], []
    min_px = 500 * k * k
    for s, im in read_slices(rd, legal, Path(cache_dir) if cache_dir else None, tag).items():
        if (im > 0).sum() < min_px:
            continue
        sm, m = score_map(im, r1, r2, 1.0, 3.0 * k)
        zs.append((s + 0.5) * f)
        maps.append(sm)
        masks.append(m)
    if len(zs) < 5:
        raise SystemExit(f"only {len(zs)} usable legal slices; cannot estimate an umbilicus")
    yx = track(zs, maps, masks)
    zs = np.asarray(zs)
    y0, x0 = (yx[:, 0] + 0.5) * f, (yx[:, 1] + 0.5) * f
    zq = np.unique(np.r_[np.arange(0, Z, step), Z - 1]).astype(float)
    py, px, (my, mx) = curve(zs, y0, x0, zq)
    lo, hi = float(zs.min()), float(zs.max())
    res = {
        "control_points": [{"z": int(z), "y": round(float(y), 1), "x": round(float(x), 1)} for z, y, x in zip(zq, py, px)],
        "slice_estimates_zyx": [[round(float(a), 1) for a in t] for t in zip(zs, y0, x0)],
        "metadata": {
            "volume": volume,
            "volume_id": vid,
            "volume_shape_zyx": [int(v) for v in shape0],
            "coordinate_level": 0,
            "method": (f"radial-alignment score of sheet normals (annulus {R1}-{R2} px at 16x, scaled), z-window "
                       f"+-{WIN_Z}, prior {PRIOR}; robust Gaussian smoother sigma {SMOOTH_Z}; outside the read z range "
                       f"decays to the mean centre over {DECAY_Z} voxels"),
            "level": lv.path,
            "level_factor": f,
            "step": int(step),
            "slices_used": len(zs),
            "legal_z_used": [lo, hi],
            "reserved_z0": r0,
            "extrapolated_z": [[0, int(lo)], [int(hi), Z - 1]],
            "mean_centre_yx": [round(float(my), 1), round(float(mx), 1)],
            "bytes_read": rd.bytes_read,
            "note": ("reserved part extrapolated, not read" if r0 is not None else "not a judged scan")
                    + "; reference-free (no organiser umbilicus used)",
        },
    }
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
        if verbose:
            print(f"wrote {out}: {len(zq)} control points, legal z {lo:.0f}-{hi:.0f}, {rd.bytes_read / 1e6:.1f} MB read")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(prog="ink3d umbilicus", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    a = p.parse_args(argv)
    estimate(a.volume, a.level, a.step, a.out, a.cache)
    return 0


def add_args(p):
    p.add_argument("--volume", required=True, help="OME-Zarr scan (local folder or URL)")
    p.add_argument("--out", required=True, type=Path, help="output umbilicus JSON (level-0 voxels)")
    p.add_argument("--level", default="auto", help="pyramid level to read (default: the 16x level)")
    p.add_argument("--step", type=int, default=128, help="z spacing of sampled slices and control points (level-0)")
    p.add_argument("--cache", type=Path, default=None, help="optional folder to cache the read slices")


if __name__ == "__main__":
    sys.exit(main())
