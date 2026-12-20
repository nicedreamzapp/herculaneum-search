"""ink3d predict: run the frozen crop pipeline over a whole volume or a z-range (z-ROI) and write a float ink zarr.

  ink3d predict --volume <zarr path or URL> --umbilicus <file> [--z-start N --z-end M] --out ink.zarr
      [--device cuda|mps|cpu] [--precision auto|fp32|fp16|bf16|tf32] [--level auto|N] [--voxel-um UM] [--i-am-the-judge]
  ink3d preflight --volume <zarr path or URL> [--umbilicus <file>] [region flags]   (no GPU; reads a small legal sample)
  ink3d umbilicus --volume <zarr path or URL> --out umb.json   (no GPU; estimated from legal low-res slices only)

Input checks before any crop is read: the pyramid level is chosen by physical voxel size (7.5-10 um, else refused);
the reader zoom is 1.18 * voxel_um / 9.366 (1.18 on PHerc0841); non-uint8 scans get a validated conversion to the uint8
range the models expect; regions touching the reserved top third of the 13 judged scans are refused unless
--i-am-the-judge is given; the scroll centre is taken per z slice from the umbilicus, with a warning where the region
leaves the umbilicus z range.

Tiling: 256^3 crops on a stride of 128 voxels, anchored at voxel 0 of the scan, plus one extra crop flush with each
far edge of the region. Each crop is processed on its own (nothing outside it is read except the umbilicus).
Blending: every crop's ink is weighted by a 3D Hann window, w(i) = sin^2(pi (i + 0.5) / 256) per axis, times its
sheet mask, and overlapping crops are averaged with those weights. At stride 128 the 1D windows of neighbouring crops
sum to exactly 1 (sin^2 + cos^2), so every voxel is a smooth partition-of-unity blend and every voxel lies in the
central half of some crop, where the sheet splitting sees context on all sides.

Output (OME-Zarr v2 group): array "0", float32, scan shape and coordinates, chunks 128^3; ink probability 0..1 on
recto-surface voxels, 0 elsewhere (no sheet, outside the region). Per-crop results are kept in <out>/crops/ in the
same packed format as our research runs; finished crops are skipped on a rerun (resume-safe) only if their stored key
(weights sha256 + every setting that changes a crop) matches the current run.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SIDE, STRIDE, CHUNK = 256, 128, 128


# ---------------------------------------------------------------- inputs


def open_volume(root: str, level_path: str):
    """One resolution level of an OME-Zarr (v2 or v3), local folder or http(s)/s3 URL."""
    import zarr

    try:
        node = zarr.open(root, mode="r")
    except ImportError as e:
        raise SystemExit(f"reading a URL needs the remote extra: pip install -e \".[remote]\" ({e})")
    if hasattr(node, "shape"):
        return node
    return node[str(level_path)]


def load_umbilicus(path: Path):
    """Return f(z) -> (y, x) (kept for scripts that used it; the CLI uses volume.Umbilicus)."""
    from .volume import Umbilicus

    return Umbilicus(path).at


def axis_starts(lo: int, hi: int) -> list[int]:
    """Crop starts along one axis covering [lo, hi): the stride-128 grid anchored at 0, plus crops flush with lo/hi."""
    if hi - lo < SIDE:
        raise SystemExit(f"region [{lo}, {hi}) is shorter than one {SIDE}-voxel crop")
    first = -(-lo // STRIDE) * STRIDE
    return sorted({*range(first, hi - SIDE + 1, STRIDE), lo, hi - SIDE})


class Scan:
    """Everything resolved about the input before any crop is read: level, voxel size, zoom, guard, intensity rule."""

    def __init__(self, args, sample_for_intensity=True):
        from . import volume as V

        self.info = V.describe(args.volume)
        self.level, self.voxel_um, notes = V.choose_level(self.info, args.level, args.voxel_um)
        for n in notes:
            print(n, flush=True)
        self.factor = self.level.factor
        self.shape0 = self.info.levels[0].shape
        self.shape = tuple(int(v) for v in self.level.shape)
        self.dtype = self.level.dtype
        self.scale = V.reader_scale(self.voxel_um)
        self.umb = V.Umbilicus(args.umbilicus) if getattr(args, "umbilicus", None) else None
        self.box = ((args.z_start or 0, self.shape[0] if args.z_end is None else args.z_end),
                    (args.y_start or 0, self.shape[1] if args.y_end is None else args.y_end),
                    (args.x_start or 0, self.shape[2] if args.x_end is None else args.x_end))
        for (lo, hi), n in zip(self.box, self.shape):
            if not 0 <= lo < hi <= n:
                raise SystemExit(f"region {self.box} is outside the volume {self.shape}")
        self.args = args
        self.array = None
        self.intensity = None
        self.sample = None

    def guard(self):
        from . import volume as V

        return V.guard(self.args.volume, self.shape0, *self.box[0], self.factor, self.args.i_am_the_judge)

    def open(self):
        if self.array is None:
            self.array = open_volume(self.info.root, self.level.path)
        return self.array

    def centre_mid(self):
        if self.umb is None:
            return None
        z = 0.5 * (self.box[0][0] + self.box[0][1]) * self.factor
        y, x = self.umb.at(z)
        return y / self.factor, x / self.factor

    def take_sample(self, n=6):
        from . import volume as V

        if self.sample is None:
            self.sample, self.sample_origins = V.legal_sample(self.open(), self.args.volume, self.shape0, self.factor,
                                                              self.centre_mid(), self.box, n=n)
        return self.sample

    def fit_intensity(self):
        from . import volume as V

        if self.intensity is None:
            sample = None if self.dtype == "uint8" else self.take_sample()
            self.intensity = V.fit_intensity(self.dtype, sample, self.args.intensity_window)
        return self.intensity

    def centre_per_z(self, z0: int):
        """(cy, cx) arrays, one value per z slice of the crop starting at z0, in this level's voxels."""
        z = (z0 + np.arange(SIDE)) * self.factor
        y, x = self.umb.at(z)
        return np.asarray(y) / self.factor, np.asarray(x) / self.factor

    def umbilicus_warning(self):
        if self.umb is None or self.umb.z_range is None:
            return None
        z0, z1 = (v * self.factor for v in self.box[0])
        out = self.umb.outside(z0, z1)
        if out:
            lo, hi = self.umb.z_range
            return (f"WARNING: {out} of the {int(z1 - z0)} level-0 z slices of this region lie outside the umbilicus "
                    f"points (z {lo:g} to {hi:g}); there the nearest end point is held constant, which may flip the "
                    "recto side if the scroll axis drifts. Extend the umbilicus file to cover the region.")
        return None


def weight_digests() -> dict:
    from .weights import BACKBONE, BACKBONE_DIGEST, FILES

    d = {name: sha for name, (_, sha) in FILES.items()}
    d[BACKBONE] = BACKBONE_DIGEST
    return d


def cache_key(scan: Scan) -> tuple[str, dict]:
    """Digest of everything that changes a crop's output: weights, pipeline settings, zoom, level, intensity rule,
    umbilicus file. A cached crop is reused only if its stored key matches."""
    from . import __version__
    from . import pipeline as P

    spec = dict(version=__version__, weights=weight_digests(), settings=P.settings(), level=scan.level.path,
                level_factor=scan.factor, intensity=scan.intensity.as_dict(),
                umbilicus=scan.umb.digest if scan.umb else None, centre="per z slice")
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(), spec


# ---------------------------------------------------------------- crop files


def crop_path(folder: Path, origin) -> Path:
    return folder / "cube_{}_{}_{}.npz".format(*origin)


def is_complete(path: Path, key: str | None = None) -> bool:
    """A finished crop file; with key, only if it was made with exactly these weights and settings."""
    try:
        with np.load(path) as z:
            if "sheets" not in z.files or not all(z[k] is not None for k in z.files):
                return False
            return key is None or ("key" in z.files and str(z["key"]) == key)
    except Exception:
        return False


def save_atomic(path: Path, arrays: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- blending + output

_h = np.sin(np.pi * (np.arange(SIDE) + 0.5) / SIDE) ** 2
HANN = (_h[:, None, None] * _h[None, :, None] * _h[None, None]).astype(np.float32)


def write_blended(out: Path, crops: Path, origins, shape, box, voxel_um, run_meta=None):
    """Hann-blend all crops into <out>/0 (float32), writing only voxels inside box = ((z0,z1),(y0,y1),(x0,x1))."""
    from numcodecs import Blosc

    from .pipeline import unpack

    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    level = out / "0"
    level.mkdir(parents=True, exist_ok=True)
    (out / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (out / ".zattrs").write_text(json.dumps({
        "multiscales": [{"version": "0.4", "name": "ink",
                         "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
                         "datasets": [{"path": "0", "coordinateTransformations": [
                             {"type": "scale", "scale": [voxel_um or 1.0] * 3}]}]}],
        "encoding": "float32 ink probability 0..1 on recto-surface voxels, 0 elsewhere",
        "ink3d": {"crop": SIDE, "stride": STRIDE, "blend": "3D Hann sin^2 x sheet mask", **(run_meta or {})},
    }))
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": list(shape), "chunks": [CHUNK] * 3, "dtype": "<f4", "fill_value": 0.0,
        "order": "C", "filters": None, "dimension_separator": "/", "compressor": codec.get_config()}))

    users: dict[tuple, list] = {}
    for o in origins:
        lo, hi = np.array(o) // CHUNK, -(-(np.array(o) + SIDE) // CHUNK)
        for c in np.ndindex(*(hi - lo)):
            users.setdefault(tuple(int(v) for v in lo + c), []).append(o)
    cache: dict = {}
    for chunk, near in sorted(users.items()):
        c0 = np.array(chunk) * CHUNK
        total = np.zeros((CHUNK,) * 3, np.float32)
        weight = np.zeros((CHUNK,) * 3, np.float32)
        cache = {o: v for o, v in cache.items() if o[0] + SIDE > c0[0]}  # chunks come in z order
        if len(cache) > 48:
            cache = {o: v for o, v in cache.items() if o in near}
        for o in near:
            if o not in cache:
                with np.load(crop_path(crops, o)) as z:
                    cache[o] = unpack({k: z[k] for k in z.files})
            if cache[o] is None:
                continue
            mask, ink = cache[o]
            start = c0 - np.array(o)
            src = tuple(slice(max(s, 0), min(s + CHUNK, SIDE)) for s in start)
            dst = tuple(slice(a.start - s, a.stop - s) for a, s in zip(src, start))
            w = HANN[src] * mask[src]
            total[dst] += ink[src] * w
            weight[dst] += w
        ink = np.where(weight > 0, total / np.maximum(weight, 1e-30), 0).astype(np.float32)
        # keep only the requested region; keep what an earlier run wrote elsewhere in this chunk
        inside = np.zeros((CHUNK,) * 3, bool)
        sl = tuple(slice(max(b[0] - c, 0), max(min(b[1] - c, CHUNK), 0)) for b, c in zip(box, c0))
        inside[sl] = True
        path = level.joinpath(*map(str, chunk))
        if path.is_file():
            old = np.frombuffer(codec.decode(path.read_bytes()), np.float32).reshape((CHUNK,) * 3)
            ink = np.where(inside, ink, old)
        else:
            ink = np.where(inside, ink, 0)
        # chunks at the far volume edge are still stored full size (zarr v2 convention)
        if ink.any():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(codec.encode(np.ascontiguousarray(ink, np.float32).tobytes()))


# ---------------------------------------------------------------- predict


def predict(args):
    import torch

    from . import __version__
    from . import pipeline as P
    from .volume import READER_PX_UM
    from .weights import ensure_all

    scan = Scan(args)
    status = scan.guard()
    print(f"reserved-region check: {status}", flush=True)
    if status.startswith("JUDGE MODE"):
        print("!" * 100 + "\n--i-am-the-judge: reading a reserved region of a judged scan. Only the prize judges may "
              "do this.\n" + "!" * 100, flush=True)
    if scan.umb is None:
        raise SystemExit("--umbilicus is required for predict")
    intensity = scan.fit_intensity()
    scale = P.set_scale(scan.voxel_um)
    dev = P.set_device(args.device)
    precision = P.set_precision(args.precision)
    key, spec = cache_key(scan)
    print(f"scan {scan.info.root} level {scan.level.path or '(given)'}: {scan.voxel_um:g} um/voxel "
          f"({scan.info.voxel_source}), {scan.dtype}; reader zoom {scale:.6g}x -> {READER_PX_UM:.4f} um/pixel; "
          f"intensity: {intensity.rule}; device {dev.type}, precision {precision}", flush=True)
    warn = scan.umbilicus_warning()
    if warn:
        print(warn, flush=True)

    shape, box = scan.shape, scan.box
    starts = [axis_starts(lo, hi) for lo, hi in box]
    origins = [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]]
    volume = scan.open()

    out: Path = args.out
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    (crops / "settings.json").write_text(json.dumps(dict(key=key, **spec), indent=1))
    existing = [o for o in origins if crop_path(crops, o).is_file()]
    todo = [o for o in origins if not is_complete(crop_path(crops, o), key)]
    stale = len(existing) - (len(origins) - len(todo))
    print(f"volume {shape}, region {box}, {len(origins)} crops ({len(origins) - len(todo)} already done"
          + (f", {stale} cached with other weights/settings will be recomputed" if stale else "")
          + f"), device {dev}", flush=True)

    if todo and not args.no_lowres_skip:
        from .lowres import empty_crops

        empty, note = empty_crops(scan, todo)
        print(note, flush=True)
        for o in empty:  # no papyrus anywhere in the crop (checked at low resolution, see lowres.py)
            save_atomic(crop_path(crops, o), dict(sheets=np.array(0), key=np.array(key)))
        todo = [o for o in todo if o not in empty]

    from .reuse import WindowCache, crop_order

    todo = crop_order(todo)  # tile order: neighbouring crops share atlas windows (any order gives the same output)
    cache = WindowCache(args.cache_gb * 1e9)
    cache.plan(todo)
    models = None
    log = open(out / "crops.log", "a")
    t_all = time.time()
    for i, o in enumerate(todo, 1):
        t0 = time.time()
        cache.begin(i - 1)
        raw = intensity.apply(np.asarray(volume[o[0]:o[0] + SIDE, o[1]:o[1] + SIDE, o[2]:o[2] + SIDE]))
        if not raw.any():  # outside the scroll mask: nothing to read, skip without touching the GPU
            save_atomic(crop_path(crops, o), dict(sheets=np.array(0), key=np.array(key)))
            continue
        if models is None:
            models = P.load_models(ensure_all())
        res = P.process_crop(models, raw, o, scan.centre_per_z(o[0]), cache)
        save_atomic(crop_path(crops, o), dict(res, key=np.array(key)))
        dt = time.time() - t0
        line = f"crop {i}/{len(todo)} {list(o)} sheets {int(res['sheets'])} {dt:.1f} s"
        print(line, flush=True)
        log.write(json.dumps({"origin": list(o), "sheets": int(res["sheets"]), "seconds": round(dt, 2)}) + "\n")
        log.flush()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
    print(f"{len(todo)} crops in {time.time() - t_all:.0f} s; {cache.stats()}; blending", flush=True)
    meta = dict(version=__version__, voxel_um=scan.voxel_um, voxel_um_source=scan.info.voxel_source,
                level=scan.level.path, reader_scale=scale, reader_px_um=READER_PX_UM, intensity=intensity.as_dict(),
                umbilicus_sha256=scan.umb.digest, reserved_check=status, cache_key=key, weights_sha256=weight_digests(),
                precision=precision)
    write_blended(out, crops, origins, shape, box, scan.voxel_um, meta)
    print("wrote", out, flush=True)


# ---------------------------------------------------------------- preflight

# Measured 12/19 on PHerc0841 (day2/engineering/RESULT.md, day2/fastmath/RESULT.md): M5 per-stage timings with the
# atlas window reuse at its large-run rate (10.1 of 27 windows per crop), fp32 and fp16. A100 NOT measured: fp32 is the
# measured T4 74 s/crop of the old code scaled by the FP32 peak ratio 19.5/8.1; fp16 applies a tensor-core factor of
# 0.23-0.54 (conv/matmul share 0.7-0.9 of model time, realistic speed-up 3-8x) to that. Small regions run slower.
SEC_PER_CROP = {"Apple M5 fp32": 33.1, "Apple M5 fp16": 18.5, "A100 fp32 (est.)": 16.7,
                "A100 fp16 (est. best)": 3.8, "A100 fp16 (est. worst)": 9.0}


def preflight(args) -> dict:
    """Metadata, a small legal intensity sample, zoom, crop count and runtime estimate. Prints a report, returns it."""
    from . import volume as V

    scan = Scan(args)
    try:
        status = scan.guard()
    except SystemExit as e:
        status = f"predict would refuse: {e}"
    r = dict(volume=args.volume, levels=[(lv.path, lv.shape, lv.dtype, round(scan.info.level_um(lv), 4))
                                         for lv in scan.info.levels],
             level=scan.level.path, voxel_um=scan.voxel_um, voxel_source=scan.info.voxel_source, shape=scan.shape,
             dtype=scan.dtype, reader_scale=scan.scale, reserved_check=status, region=scan.box)
    if scan.umb is not None:
        r["umbilicus"] = dict(z_range=scan.umb.z_range, constant=scan.umb.const is not None,
                              warning=scan.umbilicus_warning())
    if not args.no_sample:
        try:
            smp = scan.take_sample(args.sample_blocks)
            nz = smp[smp != 0]
            r["sample"] = dict(blocks=scan.sample_origins, nonzero_fraction=round(float(nz.size / max(smp.size, 1)), 4),
                               pct_nonzero={p: float(np.percentile(nz, p)) for p in (1, 50, 99)} if nz.size else None,
                               ref_pherc0841={1: V.REF_P1, 50: V.REF_P50, 99: V.REF_P99})
            r["intensity"] = scan.fit_intensity().rule
        except SystemExit as e:
            r["intensity"] = f"would refuse: {e}"
    else:
        r["intensity"] = "uint8 as is" if scan.dtype == "uint8" else "needs a legal sample (run without --no-sample)"
    n = int(np.prod([len(axis_starts(lo, hi)) for lo, hi in scan.box]))
    r["crops"] = n
    r["hours"] = {k: round(n * v / 3600, 1) for k, v in SEC_PER_CROP.items()}
    if not args.quiet:
        print(f"volume     {args.volume}")
        print("levels     " + "; ".join(f"{p or '(given)'}: {s} {d} {u} um" for p, s, d, u in r["levels"]))
        print(f"using      level {r['level'] or '(given)'}: {scan.voxel_um:g} um/voxel ({scan.info.voxel_source}), "
              f"shape {scan.shape}, {scan.dtype}")
        print(f"zoom       {scan.scale:.6g}x (1.18 * {scan.voxel_um:g} / 9.366) -> {V.READER_PX_UM:.4f} um per reader pixel")
        print(f"region     {scan.box}; reserved check: {status}")
        if "umbilicus" in r:
            u = r["umbilicus"]
            print("umbilicus  " + ("constant centre" if u["constant"] else f"z {u['z_range'][0]:g} to {u['z_range'][1]:g}")
                  + (f"\n{u['warning']}" if u["warning"] else ""))
        if "sample" in r:
            s = r["sample"]
            print(f"sample     {len(s['blocks'])} legal blocks of 128^3, nonzero {s['nonzero_fraction']:.1%}, "
                  f"nonzero p1/p50/p99 {s['pct_nonzero']} (PHerc0841 uint8: 17/90/182)")
        print(f"intensity  {r['intensity']}")
        print(f"crops      {n} of 256^3 at stride {STRIDE} (all-zero crops outside the scroll are skipped in ~0 s); "
              + ", ".join(f"{k} {v} h" for k, v in r["hours"].items()) + " if every crop holds scroll")
    return r


def _region_args(q):
    q.add_argument("--volume", required=True, help="OME-Zarr scan: local folder or URL (a group, or one level array)")
    q.add_argument("--z-start", type=int, help="region in voxels of the level read")
    q.add_argument("--z-end", type=int, help="exclusive")
    q.add_argument("--y-start", type=int, help="optional y/x limits (default: whole plane)")
    q.add_argument("--y-end", type=int)
    q.add_argument("--x-start", type=int)
    q.add_argument("--x-end", type=int)
    q.add_argument("--level", default="auto",
                   help="pyramid level; default auto = the level whose voxel size is in 7.5-10 um, nearest 9.366 um. "
                        "A level outside that range is refused.")
    q.add_argument("--voxel-um", type=float, default=None,
                   help="level-0 voxel size in um; default from the scan metadata or name. Sets the reader zoom "
                        "(1.18 * voxel_um / 9.366).")
    q.add_argument("--intensity-window", type=float, nargs=2, metavar=("LO", "HI"),
                   help="non-uint8 scans only: map LO..HI linearly to the uint8 range the models expect (17..182)")
    q.add_argument("--i-am-the-judge", action="store_true",
                   help="allow the reserved top third of the 13 judged scans (prize judges only)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ink3d", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("predict", help="ink for a whole volume or a z-range")
    _region_args(q)
    q.add_argument("--umbilicus", required=True, type=Path, help="scroll umbilicus file (JSON or z,y,x text), level-0 voxels")
    q.add_argument("--out", required=True, type=Path, help="output OME-Zarr folder (reruns resume here)")
    q.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    q.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16", "tf32"), default="auto",
                   help="model precision (default auto: fp16 on CUDA and MPS, fp32 on CPU). fp32 = the reference "
                        "output; fp16/bf16 = autocast around the model forwards only; tf32 = fp32 weights with TF32 "
                        "tensor cores (CUDA only). Part of the crop cache key, so precisions never mix")
    q.add_argument("--cache-gb", type=float, default=8.0,
                   help="RAM for reusing atlas windows between neighbouring crops (default 8; never changes the "
                        "output, more RAM = fewer recomputed windows; 0 = off)")
    q.add_argument("--no-lowres-skip", action="store_true",
                   help="read every crop at full resolution instead of skipping crops a low-res level shows empty")
    f = sub.add_parser("preflight", help="check a scan before a run (metadata + a small legal sample, no GPU)")
    _region_args(f)
    f.add_argument("--umbilicus", type=Path, help="scroll umbilicus file (to report its z coverage)")
    f.add_argument("--sample-blocks", type=int, default=6, help="legal 128^3 blocks read for percentiles (default 6)")
    f.add_argument("--no-sample", action="store_true", help="metadata only, read no voxels")
    f.add_argument("--json", action="store_true", help="also print the report as JSON")
    f.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)
    u = sub.add_parser("umbilicus", help="estimate a scroll umbilicus from legal low-res slices (no GPU)")
    from . import umbilicus as U

    U.add_args(u)
    w = sub.add_parser("fetch-weights", help="download and verify all weights, then exit")
    del w
    args = p.parse_args(argv)
    if args.cmd == "fetch-weights":
        from .weights import ensure_all
        print(ensure_all())
    elif args.cmd == "umbilicus":
        from . import umbilicus as U

        U.estimate(args.volume, args.level, args.step, args.out, args.cache)
    elif args.cmd == "preflight":
        r = preflight(args)
        if args.json:
            print(json.dumps(r, default=str, indent=1))
    else:
        predict(args)


if __name__ == "__main__":
    sys.exit(main())
