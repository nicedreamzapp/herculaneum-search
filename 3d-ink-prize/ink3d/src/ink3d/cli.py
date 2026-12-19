"""ink3d predict: run the frozen crop pipeline over a whole volume or a z-range (z-ROI) and write a float ink zarr.

  ink3d predict --volume <zarr path or URL> --umbilicus <file> [--z-start N --z-end M] --out ink.zarr
      [--device cuda|mps|cpu]

Tiling: 256^3 crops on a stride of 128 voxels, anchored at voxel 0 of the scan, plus one extra crop flush with each
far edge of the region. Each crop is processed on its own (nothing outside it is read except the umbilicus).
Blending: every crop's ink is weighted by a 3D Hann window, w(i) = sin^2(pi (i + 0.5) / 256) per axis, times its
sheet mask, and overlapping crops are averaged with those weights. At stride 128 the 1D windows of neighbouring crops
sum to exactly 1 (sin^2 + cos^2), so every voxel is a smooth partition-of-unity blend and every voxel lies in the
central half of some crop, where the sheet splitting sees context on all sides.

Output (OME-Zarr v2 group): array "0", float32, scan shape and coordinates, chunks 128^3; ink probability 0..1 on
recto-surface voxels, 0 elsewhere (no sheet, outside the region). Per-crop results are kept in <out>/crops/ in the
same packed format as our research runs; finished crops are skipped on a rerun (resume-safe).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SIDE, STRIDE, CHUNK = 256, 128, 128


# ---------------------------------------------------------------- inputs


def open_volume(path: str, level: str = "0"):
    """One resolution level of an OME-Zarr (v2 or v3), local folder or http(s)/s3 URL."""
    import zarr

    node = zarr.open(path, mode="r")
    if hasattr(node, "shape"):
        return node
    return node[str(level)]


def load_umbilicus(path: Path):
    """Return f(z) -> (y, x). Accepts {"centre_yx": [y, x]}, {"points_zyx": [...]}, a JSON list of [z, y, x] or of
    {"z","y","x"} objects, or a text/CSV file with z, y, x per line (a header line naming the axes is honoured)."""
    text = Path(path).read_text()
    pts = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and "centre_yx" in data:
        y, x = (float(v) for v in data["centre_yx"])
        return lambda z: (y, x)
    if isinstance(data, dict):
        if "points_zyx" in data:
            pts = np.asarray(data["points_zyx"], float)
        elif "points_xyz" in data:
            pts = np.asarray(data["points_xyz"], float)[:, ::-1]
        elif "control_points" in data:
            data = data["control_points"]
    if pts is None and isinstance(data, list):
        if data and isinstance(data[0], dict):
            pts = np.array([[p["z"], p["y"], p["x"]] for p in data], float)
        else:
            pts = np.asarray(data, float)
    if pts is None:  # text / csv
        lines = [ln.replace(",", " ").split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        order = [0, 1, 2]
        try:
            float(lines[0][0])
        except ValueError:
            head = [h.lower() for h in lines.pop(0)]
            order = [head.index(a) for a in "zyx"]
        pts = np.array([[float(r[i]) for i in order] for r in lines])
    pts = pts[np.argsort(pts[:, 0])]
    zs, ys, xs = pts[:, 0], pts[:, 1], pts[:, 2]
    return lambda z: (float(np.interp(z, zs, ys)), float(np.interp(z, zs, xs)))


def axis_starts(lo: int, hi: int) -> list[int]:
    """Crop starts along one axis covering [lo, hi): the stride-128 grid anchored at 0, plus crops flush with lo/hi."""
    if hi - lo < SIDE:
        raise SystemExit(f"region [{lo}, {hi}) is shorter than one {SIDE}-voxel crop")
    first = -(-lo // STRIDE) * STRIDE
    return sorted({*range(first, hi - SIDE + 1, STRIDE), lo, hi - SIDE})


# ---------------------------------------------------------------- crop files


def crop_path(folder: Path, origin) -> Path:
    return folder / "cube_{}_{}_{}.npz".format(*origin)


def is_complete(path: Path) -> bool:
    try:
        with np.load(path) as z:
            return "sheets" in z.files and all(z[k] is not None for k in z.files)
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


def write_blended(out: Path, crops: Path, origins, shape, box, voxel_um):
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
        "ink3d": {"crop": SIDE, "stride": STRIDE, "blend": "3D Hann sin^2 x sheet mask"},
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

    from . import pipeline as P
    from .weights import ensure_all

    dev = P.set_device(args.device)
    volume = open_volume(args.volume, args.level)
    shape = tuple(int(v) for v in volume.shape)
    box = ((args.z_start or 0, shape[0] if args.z_end is None else args.z_end),
           (args.y_start or 0, shape[1] if args.y_end is None else args.y_end),
           (args.x_start or 0, shape[2] if args.x_end is None else args.x_end))
    for (lo, hi), n in zip(box, shape):
        if not 0 <= lo < hi <= n:
            raise SystemExit(f"region {box} is outside the volume {shape}")
    starts = [axis_starts(lo, hi) for lo, hi in box]
    origins = [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]]
    centre_at = load_umbilicus(args.umbilicus)

    out: Path = args.out
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    todo = [o for o in origins if not is_complete(crop_path(crops, o))]
    print(f"volume {shape}, region {box}, {len(origins)} crops ({len(origins) - len(todo)} already done), "
          f"device {dev}", flush=True)

    models = None
    log = open(out / "crops.log", "a")
    t_all = time.time()
    for i, o in enumerate(todo, 1):
        t0 = time.time()
        raw = np.asarray(volume[o[0]:o[0] + SIDE, o[1]:o[1] + SIDE, o[2]:o[2] + SIDE])
        if raw.dtype != np.uint8:
            raise SystemExit(f"expected a uint8 scan, got {raw.dtype}")
        if not raw.any():  # outside the scroll mask: nothing to read, skip without touching the GPU
            save_atomic(crop_path(crops, o), dict(sheets=np.array(0)))
            continue
        if models is None:
            models = P.load_models(ensure_all())
        centre = centre_at(o[0] + SIDE / 2)
        res = P.process_crop(models, raw, o, centre)
        save_atomic(crop_path(crops, o), res)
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
    print(f"{len(todo)} crops in {time.time() - t_all:.0f} s; blending", flush=True)
    write_blended(out, crops, origins, shape, box, args.voxel_um)
    print("wrote", out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ink3d", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("predict", help="ink for a whole volume or a z-range")
    q.add_argument("--volume", required=True, help="OME-Zarr scan: local folder or URL")
    q.add_argument("--umbilicus", required=True, type=Path, help="scroll umbilicus file (JSON or z,y,x text)")
    q.add_argument("--out", required=True, type=Path, help="output OME-Zarr folder (reruns resume here)")
    q.add_argument("--z-start", type=int)
    q.add_argument("--z-end", type=int, help="exclusive")
    q.add_argument("--y-start", type=int, help="optional y/x limits (default: whole plane)")
    q.add_argument("--y-end", type=int)
    q.add_argument("--x-start", type=int)
    q.add_argument("--x-end", type=int)
    q.add_argument("--level", default="0", help="pyramid level to read (the one nearest 8-9.4 um; default 0)")
    q.add_argument("--voxel-um", type=float, default=None, help="written to the output metadata only")
    q.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    w = sub.add_parser("fetch-weights", help="download and verify all weights, then exit")
    del w
    args = p.parse_args(argv)
    if args.cmd == "fetch-weights":
        from .weights import ensure_all
        print(ensure_all())
    else:
        predict(args)


if __name__ == "__main__":
    sys.exit(main())
