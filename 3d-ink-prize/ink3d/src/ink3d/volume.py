"""Scan inputs: metadata, voxel size, pyramid level, reader zoom, intensity conversion and the reserved-region guard.

Everything here reads metadata only (.zattrs/.zarray/zarr.json/metadata.json), except `legal_sample`, which reads a few
chunk-aligned 128^3 blocks from the legal part of a scan (never from a reserved region).
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- reader zoom

# The frozen pipeline zooms every flattened sheet 1.18x in-plane before argus-v3 reads it. 1.18 was tuned on PHerc0841
# (9.366 um), i.e. the reader sees pixels of 9.366 / 1.18 = 7.937 um. For any other voxel size we keep that same pixel
# size: scale = 1.18 * voxel_um / 9.366. At 9.366 um this is exactly 1.18 (outputs identical to the frozen runs);
# at 9.362 um it is 1.1795 (same 453-pixel grid as 1.18); at 8.64 um it is 1.0886.
# (voxel_um / 7.9 would give 1.1856 at 9.366 um, a 455-pixel grid instead of 453, so the frozen output would change.)
REF_UM = 9.366
REF_SCALE = 1.18
READER_PX_UM = REF_UM / REF_SCALE  # 7.937 um per reader pixel

# Pyramid levels we accept: the surface models and the reader were only ever run on 7.9-9.4 um data.
# The upper bound is also the contest crop rule: one crop is 256 voxels and may not exceed 2.5 mm, so the voxel size
# may not exceed 2500 / 256 = 9.765625 um. Anything coarser is refused (no crop-shrinking option; resample instead).
MAX_CROP_MM = 2.5
CROP_VOXELS = 256  # keep equal to cli.SIDE
LEVEL_UM_RANGE = (7.5, 1000.0 * MAX_CROP_MM / CROP_VOXELS)  # (7.5, 9.765625)


def reader_scale(voxel_um: float) -> float:
    return REF_SCALE * (float(voxel_um) / REF_UM)


# ---------------------------------------------------------------- metadata


def _is_url(s: str) -> bool:
    return str(s).startswith(("http://", "https://", "s3://"))


def _https(s: str) -> str:
    if s.startswith("s3://"):
        bucket, _, key = s[5:].partition("/")
        return f"https://{bucket}.s3.amazonaws.com/{key}"
    return s


def read_json(base: str, rel: str):
    """JSON file `rel` under a local folder or URL, or None if it does not exist."""
    try:
        if _is_url(base):
            with urllib.request.urlopen(f"{_https(base).rstrip('/')}/{rel}", timeout=30) as r:
                return json.loads(r.read())
        p = Path(base) / rel
        return json.loads(p.read_text()) if p.is_file() else None
    except Exception:
        return None


def _array_meta(base: str):
    """(shape, dtype, chunks) of a zarr v2 or v3 array at `base`, or None."""
    a = read_json(base, ".zarray")
    if a:
        return tuple(a["shape"]), np.dtype(a["dtype"]).name, tuple(a["chunks"])
    a = read_json(base, "zarr.json")
    if a and a.get("node_type") == "array":
        chunks = a.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape")
        return tuple(a["shape"]), np.dtype(a["data_type"]).name, tuple(chunks) if chunks else None
    return None


_UNIT_UM = {"micrometer": 1.0, "micron": 1.0, "um": 1.0, "millimeter": 1000.0, "mm": 1000.0, "nanometer": 1e-3}


@dataclass
class Level:
    path: str
    shape: tuple
    dtype: str
    chunks: tuple | None
    factor: float  # voxel size relative to level 0


@dataclass
class VolumeInfo:
    root: str                     # group (or the array itself if there is no group)
    levels: list = field(default_factory=list)
    voxel_um: float | None = None  # level 0
    voxel_source: str = "unknown"
    given_level: str | None = None  # set when --volume pointed straight at one array

    def level_um(self, lv: Level):
        return None if self.voxel_um is None else self.voxel_um * lv.factor


def describe(volume: str) -> VolumeInfo:
    """Pyramid levels, dtype and voxel size of an OME-Zarr scan from metadata only."""
    volume = str(volume).rstrip("/")
    given = None
    root = volume
    if _array_meta(volume) is not None:  # pointed at one level, e.g. .../scan.zarr/0
        root, _, given = volume.rpartition("/")
        if read_json(root, ".zattrs") is None and read_json(root, "zarr.json") is None:
            shape, dtype, chunks = _array_meta(volume)
            info = VolumeInfo(root=volume, levels=[Level("", shape, dtype, chunks, 1.0)], given_level="")
            _voxel_from_name(info, volume)
            return info
    attrs = read_json(root, ".zattrs")
    if attrs is None:
        zj = read_json(root, "zarr.json") or {}
        attrs = zj.get("attributes", {})
        attrs = attrs.get("ome", attrs)
    info = VolumeInfo(root=root, given_level=given)
    ms = (attrs.get("multiscales") or [None])[0]
    if ms:
        axes = [a if isinstance(a, dict) else {"name": a} for a in ms.get("axes", [])]
        names = [a.get("name") for a in axes]
        if names and names != ["z", "y", "x"]:
            raise SystemExit(f"{volume}: axis order {names} is not z, y, x")
        scales = []
        for ds in ms["datasets"]:
            s = next((t["scale"] for t in ds.get("coordinateTransformations", []) if t.get("type") == "scale"), None)
            scales.append(s)
            meta = _array_meta(f"{root}/{ds['path']}")
            if meta is None:
                continue
            info.levels.append(Level(ds["path"], *meta, factor=1.0))
        if scales and scales[0]:
            for lv, s in zip(info.levels, scales):
                if s and scales[0][0]:
                    lv.factor = float(s[0]) / float(scales[0][0])
            units = {a.get("unit") for a in axes}
            if len(units) == 1 and next(iter(units)) in _UNIT_UM:
                info.voxel_um = float(scales[0][0]) * _UNIT_UM[next(iter(units))]
                info.voxel_source = "OME-Zarr scale + unit"
    else:  # plain group: numbered arrays
        for i in range(8):
            meta = _array_meta(f"{root}/{i}")
            if meta is None:
                break
            info.levels.append(Level(str(i), *meta, factor=2.0 ** i))
    if not info.levels:
        raise SystemExit(f"{volume}: no zarr array found (expected an OME-Zarr group or an array)")
    if info.voxel_um is None:
        _voxel_from_name(info, root)
    if info.voxel_um is None:
        md = read_json(root, "metadata.json") or {}
        try:
            px = md["scan"]["tomo"]["acquisition"]["detector"]["samplePixelSize"]  # mm
            info.voxel_um, info.voxel_source = float(px) * 1000.0, "metadata.json samplePixelSize"
        except (KeyError, TypeError, ValueError):
            pass
    return info


def _voxel_from_name(info: VolumeInfo, name: str):
    m = re.search(r"[-_](\d+(?:\.\d+)?)um", name)
    if m:
        info.voxel_um, info.voxel_source = float(m.group(1)), "volume name"


def choose_level(info: VolumeInfo, level_arg: str, voxel_um_arg: float | None):
    """Pick the pyramid level by physical voxel size. Returns (Level, voxel_um_at_that_level, note)."""
    note = []
    if voxel_um_arg is not None:
        if info.voxel_um is not None and abs(voxel_um_arg - info.voxel_um) / info.voxel_um > 0.01:
            note.append(f"WARNING: --voxel-um {voxel_um_arg} differs from the scan metadata ({info.voxel_um} um, "
                        f"{info.voxel_source}); using --voxel-um")
        info.voxel_um, info.voxel_source = float(voxel_um_arg), "--voxel-um"
    if info.voxel_um is None:
        raise SystemExit("the voxel size of this scan is not in its metadata or name: pass --voxel-um (level-0 um). "
                         "It sets the reader zoom, so it is required.")
    lo, hi = LEVEL_UM_RANGE
    table = ", ".join(f"level {lv.path or '(given)'} = {info.level_um(lv):.3f} um" for lv in info.levels)
    if info.given_level is not None:
        if level_arg not in ("auto", info.given_level):
            raise SystemExit(f"--volume points at one array ({info.given_level}); --level {level_arg} cannot apply")
        cand = [lv for lv in info.levels if lv.path == info.given_level] or info.levels[:1]
    elif level_arg == "auto":
        cand = [lv for lv in info.levels if lo <= info.level_um(lv) <= hi]
        if not cand:
            raise SystemExit(f"no pyramid level is between {lo} and {hi} um ({table}). The models were only run on "
                             f"7.9-9.4 um data, and a {CROP_VOXELS}-voxel crop must stay within {MAX_CROP_MM} mm (voxel size at most {hi:.6g} um); "
                             "resample the scan or pass --level explicitly to see this refusal per level.")
        cand = [min(cand, key=lambda lv: abs(info.level_um(lv) - REF_UM))]
    else:
        cand = [lv for lv in info.levels if lv.path == str(level_arg)]
        if not cand:
            raise SystemExit(f"--level {level_arg}: no such level ({table})")
    lv = cand[0]
    um = info.level_um(lv)
    if not lo <= um <= hi:
        raise SystemExit(f"level {lv.path} is {um:.3f} um per voxel, outside {lo}-{hi} um ({table}). The surface "
                         "models and the reader were never run at that resolution, and a "
                         f"{CROP_VOXELS}-voxel crop would be {CROP_VOXELS * um / 1000:.3f} mm (limit {MAX_CROP_MM} mm), so ink3d refuses it.")
    return lv, um, note


# ---------------------------------------------------------------- reserved regions (13 Grand Prize scans)

# Copied from verify_z_bounds.py (filled 2026-12-16 from level-0 metadata only). reserved = z >= floor(2Z/3).
RESERVED = {  # volume id: (scroll, Z, Y, X, reserved_z0)
    "20250821151825": ("PHerc0125", 20840, 8387, 8387, 13893),
    "20250821151635": ("PHerc0191", 18977, 8387, 8387, 12651),
    "20250821151803": ("PHerc0211", 19416, 7948, 7948, 12944),
    "20250821151750": ("PHerc0257", 18872, 8388, 8388, 12581),
    "20251110183117": ("PHerc0268", 14833, 12145, 12145, 9888),
    "20250821151737": ("PHerc0358", 14744, 7783, 7783, 9829),
    "20250521135224": ("PHerc0800", 24298, 9867, 9867, 16198),
    "20250821151723": ("PHerc0813", 16993, 7947, 7947, 11328),
    "20250821151701": ("PHerc0826", 16920, 8169, 8169, 11280),
    "20250820131727": ("PHerc1203", 18977, 6844, 6844, 12651),
    "20250521120456": ("PHerc1218", 23247, 7593, 7593, 15498),
    "20250521151220": ("PHerc1447", 24297, 8343, 8343, 16198),
    "20250821151648": ("PHerc1545", 20961, 7506, 7506, 13974),
}
BLOCKED = {  # other scans of the same regions: blocked entirely
    "20261202110721": ("PHerc0125", "newer scan of PHerc0125, same physical region as 20250821151825"),
    "20260319130212": ("PHerc1203", "2.403 um scan of PHerc1203, other scan of a judged scroll"),
}
JUDGED_SCROLLS = {v[0] for v in RESERVED.values()}


def identify(volume: str, shape0) -> tuple:
    """('reserved', vol_id, entry) | ('blocked', vol_id, reason) | ('other', None, None).
    Matches the 14-digit volume id in the path/URL, a judged scroll name, or the exact level-0 shape (so a renamed
    local copy of a judged scan is still recognised)."""
    s = str(volume)
    for vid in re.findall(r"(?<!\d)(\d{14})(?!\d)", s):
        if vid in BLOCKED:
            return "blocked", vid, BLOCKED[vid][1]
        if vid in RESERVED:
            return "reserved", vid, RESERVED[vid]
    shape0 = tuple(int(v) for v in shape0)
    for vid, e in RESERVED.items():
        if shape0 == e[1:4]:
            return "reserved", vid, e
        for lv in range(1, 7):  # a bare downsampled level of a judged scan: its z cannot be checked safely
            if shape0 == tuple(-(-v // 2 ** lv) for v in e[1:4]):
                return "blocked", vid, (f"this array has the shape of level {lv} of {e[0]} {vid}; open the OME-Zarr "
                                        "group instead so the reserved z range can be checked")
    m = re.search(r"PHerc[_ -]?(\d{1,4})", s, re.I)
    if m and f"PHerc{int(m.group(1)):04d}" in JUDGED_SCROLLS:
        return "blocked", None, f"unknown scan of judged scroll PHerc{int(m.group(1)):04d} (not in the table)"
    return "other", None, None


def guard(volume: str, shape0, z0: int, z1: int, factor: float, judge: bool) -> str:
    """Refuse [z0, z1) (in the read level's voxels) if it touches a reserved region, unless judge=True.
    Returns a one-line status for the log and the output metadata."""
    kind, vid, e = identify(volume, shape0)
    lz0, lz1 = int(np.floor(z0 * factor)), int(np.ceil(z1 * factor))  # level-0 z footprint
    if kind == "other":
        return "not a judged scan"
    if kind == "blocked":
        if judge:
            return f"JUDGE MODE: {e}"
        raise SystemExit(f"refused: {e}; it is reserved entirely. Judges: add --i-am-the-judge.")
    scroll, Z, _, _, r0 = e
    if lz1 <= r0:
        return f"{scroll} {vid}: z[{lz0},{lz1}) is in the legal part (reserved starts at z {r0})"
    if judge:
        return f"JUDGE MODE: {scroll} {vid} z[{lz0},{lz1}) includes the reserved top third z[{r0},{Z})"
    legal_end = int(r0 // factor)
    raise SystemExit(f"refused: {scroll} {vid} z[{lz0},{lz1}) (level-0 voxels) overlaps the reserved top third "
                     f"z[{r0},{Z}). Use --z-end {legal_end} or less, or --i-am-the-judge if you are the judge.")


# ---------------------------------------------------------------- intensity

# Nonzero-voxel percentiles of the uint8 PHerc0841 scan (60 random 128^3 chunks, z 13568-14720), the data every
# setting was tuned on: p1 = 17, p50 = 90, p99 = 182.
REF_P1, REF_P50, REF_P99 = 17.0, 90.0, 182.0


@dataclass
class Intensity:
    """How raw voxels become the uint8 the models were trained on. uint8 input is passed through untouched."""
    rule: str = "uint8 as is"
    a: float = 1.0
    b: float = 0.0

    def apply(self, raw: np.ndarray) -> np.ndarray:
        if raw.dtype == np.uint8:
            if self.rule != "uint8 as is":
                raise SystemExit(f"intensity rule {self.rule!r} was fitted for another dtype, got uint8")
            return raw
        if self.rule == "uint8 as is":
            raise SystemExit(f"got {raw.dtype} voxels but no intensity rule was fitted (internal error)")
        if self.rule == "exact cast (all values <= 255)":
            if raw.max() > 255:
                raise SystemExit(f"a crop has values > 255 ({raw.max()}), so the exact-cast rule fitted on the sample "
                                 "does not hold; pass --intensity-window LO HI")
            return raw.astype(np.uint8)
        if self.rule == "divide by 257 (uint8 expanded to uint16)":
            return (raw // 257).astype(np.uint8)
        if self.rule == "shift right 8 (uint8 stored in the high byte)":
            return (raw >> 8).astype(np.uint8)
        v = raw.astype(np.float64)
        out = np.clip(np.rint(self.a * v + self.b), 1, 255).astype(np.uint8)
        out[raw == 0] = 0  # masked background stays 0, as in the uint8 scans
        return out

    def as_dict(self):
        return {"rule": self.rule, "a": self.a, "b": self.b}


def fit_intensity(dtype: str, sample: np.ndarray | None, window: tuple | None = None) -> Intensity:
    """Choose a validated conversion to uint8 (see README, 'Data types'). Never a blind cast."""
    if np.dtype(dtype) == np.uint8:
        return Intensity()
    if window is not None:
        lo, hi = (float(v) for v in window)
        a = (REF_P99 - REF_P1) / (hi - lo)
        return Intensity(f"linear window {lo}..{hi} -> {REF_P1:g}..{REF_P99:g} (--intensity-window)", a, REF_P1 - a * lo)
    if sample is None or not sample.size:
        raise SystemExit(f"{dtype} scan: no legal sample to validate an intensity conversion; pass --intensity-window LO HI")
    nz = sample[sample != 0]
    if not nz.size:
        raise SystemExit(f"{dtype} scan: the legal sample is all zero; pass --intensity-window LO HI")
    if np.issubdtype(sample.dtype, np.integer):
        if nz.max() <= 255:
            return Intensity("exact cast (all values <= 255)")
        if (nz % 257 == 0).all():
            return Intensity("divide by 257 (uint8 expanded to uint16)")
        if (nz % 256 == 0).all():
            return Intensity("shift right 8 (uint8 stored in the high byte)")
    p1, p50, p99 = np.percentile(nz.astype(np.float64), [1, 50, 99])
    if p99 <= p1:
        raise SystemExit(f"{dtype} scan: the legal sample has no contrast (p1 = p99 = {p1}); pass --intensity-window")
    a = (REF_P99 - REF_P1) / (p99 - p1)
    it = Intensity(f"linear: sample nonzero p1..p99 ({p1:.6g}..{p99:.6g}) -> PHerc0841 uint8 {REF_P1:g}..{REF_P99:g}",
                   float(a), float(REF_P1 - a * p1))
    mid = it.a * p50 + it.b
    if abs(mid - REF_P50) > 25:
        raise SystemExit(f"{dtype} scan: after matching p1/p99 the median maps to {mid:.0f}, PHerc0841 has {REF_P50:g}; "
                         "the histogram shape is too different for a linear map. Pass --intensity-window LO HI after "
                         "checking the data.")
    return it


# ---------------------------------------------------------------- legal sample + umbilicus


def legal_sample(array, info_volume: str, shape0, factor: float, centre_yx, box=None, n: int = 6, block: int = 128):
    """A few chunk-aligned 128^3 blocks from the legal part of the requested region, spread around the scroll centre
    (never reserved voxels: every block ends below the reserved start). Returns (voxels, list of block origins)."""
    shape = tuple(int(v) for v in array.shape)
    box = box or tuple((0, v) for v in shape)
    kind, _, e = identify(info_volume, shape0)
    if kind == "blocked":
        raise SystemExit("refused to sample a scan that is reserved entirely")
    zmax = box[0][1] if kind == "other" else min(box[0][1], int(e[4] // factor))
    lo = [-(-b[0] // block) * block for b in box]  # chunk-aligned block starts inside the box
    hi = [zmax // block * block - block] + [b[1] // block * block - block for b in box[1:]]
    if any(h < l for l, h in zip(lo, hi)):
        return np.zeros(0, np.uint8), []
    cy, cx = centre_yx if centre_yx is not None else ((box[1][0] + box[1][1]) / 2, (box[2][0] + box[2][1]) / 2)
    zs = np.linspace(lo[0], hi[0], 3)
    out, origins = [], []
    for i, (z, r) in enumerate([(z, r) for z in zs for r in (0.15, 0.35)][:n]):
        ang = 2.4 * i
        y = cy + r * (box[1][1] - box[1][0]) * np.sin(ang)
        x = cx + r * (box[2][1] - box[2][0]) * np.cos(ang)
        o = [int(np.clip(round(v / block) * block, l, h)) for v, l, h in zip((z, y, x), lo, hi)]
        if tuple(o) in origins:
            continue
        assert o[0] + block <= zmax
        b = np.asarray(array[o[0]:o[0] + block, o[1]:o[1] + block, o[2]:o[2] + block])
        out.append(b.ravel())
        origins.append(tuple(o))
    return np.concatenate(out), origins


class Umbilicus:
    """Scroll centre (y, x) as a function of z. A constant centre has no z range."""

    def __init__(self, path: Path):
        text = Path(path).read_text()
        self.digest = hashlib.sha256(text.encode()).hexdigest()
        self.const = None
        self.zs = None
        pts = None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "centre_yx" in data:
            self.const = tuple(float(v) for v in data["centre_yx"])
            return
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
        self.zs, self.ys, self.xs = pts[:, 0], pts[:, 1], pts[:, 2]

    @property
    def z_range(self):
        return None if self.zs is None else (float(self.zs[0]), float(self.zs[-1]))

    def at(self, z):
        """(y, x) at z (scalar or array); outside the points' z range the end point is held (and warned about)."""
        if self.const is not None:
            if np.ndim(z):
                return np.full(np.shape(z), self.const[0]), np.full(np.shape(z), self.const[1])
            return self.const
        if np.ndim(z):
            return np.interp(z, self.zs, self.ys), np.interp(z, self.zs, self.xs)
        return float(np.interp(z, self.zs, self.ys)), float(np.interp(z, self.zs, self.xs))

    def outside(self, z0, z1):
        """How many voxels of [z0, z1) lie outside the umbilicus z range (0 for a constant centre)."""
        if self.zs is None:
            return 0
        lo, hi = self.z_range
        return int(max(0, min(z1, lo) - z0) + max(0, z1 - max(z0, hi + 1)))
