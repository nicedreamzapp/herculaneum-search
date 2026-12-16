#!/usr/bin/env python3
"""Reserved-region guard for the Vesuvius 3D Ink Detection Prize.

The highest-z third of each of the 13 Grand Prize evaluation scans is reserved.
reserved = z >= floor(2*Z/3)   (boundary rounded DOWN, so the reserved slab is never smaller)

Every loader must call check(volume_or_scroll, z0, z1) before reading voxels.
z0/z1 are level-0 voxel indices, half-open [z0, z1). For a downsampled level, pass
level-0 coordinates (multiply by 2**level) or use check(..., level=L).

Rules enforced:
  * the 13 listed scans: raise if [z0, z1) touches the reserved z range
  * PHerc0125 newer scan 20261202110721 (same physical region): its own top third is listed,
    but it is BLOCKED ENTIRELY until a registration to 20250821151825 is verified
  * any OTHER scan of those 13 scrolls (e.g. PHerc1203 20260319130212 at 2.4 um), or any
    unknown volume id given with a GP scroll name: BLOCKED ENTIRELY
  * a bare scroll name (e.g. "PHerc1447") is treated as its listed GP scan
  * the .vcd3d.zarr re-encodings of a scan share the same voxel grid (shape verified equal)

Table filled 2026-12-16 from level-0 metadata only (.zattrs / 0/.zarray / zarr.json), no voxels read.
Axis order confirmed z,y,x from multiscales axes in every volume.

CLI:
  python3 verify_z_bounds.py check <volume_or_scroll_or_path> <z0> <z1> [--level L]
  python3 verify_z_bounds.py table
  python3 verify_z_bounds.py refresh      # re-reads metadata only and compares to the table
"""
import json
import re
import sys
import urllib.request

BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com"

# scroll, volume_id, voxel_um, Z, Y, X, reserved_z0 (= floor(2Z/3)); reserved is [reserved_z0, Z)
TABLE = {
    '20250821151825': {'scroll': 'PHerc0125', 'Z': 20840, 'Y': 8387, 'X': 8387, 'reserved_z0': 13893, 'voxel_um': 9.362},
    '20250821151635': {'scroll': 'PHerc0191', 'Z': 18977, 'Y': 8387, 'X': 8387, 'reserved_z0': 12651, 'voxel_um': 9.362},
    '20250821151803': {'scroll': 'PHerc0211', 'Z': 19416, 'Y': 7948, 'X': 7948, 'reserved_z0': 12944, 'voxel_um': 9.362},
    '20250821151750': {'scroll': 'PHerc0257', 'Z': 18872, 'Y': 8388, 'X': 8388, 'reserved_z0': 12581, 'voxel_um': 9.362},
    '20251110183117': {'scroll': 'PHerc0268', 'Z': 14833, 'Y': 12145, 'X': 12145, 'reserved_z0': 9888, 'voxel_um': 8.64},
    '20250821151737': {'scroll': 'PHerc0358', 'Z': 14744, 'Y': 7783, 'X': 7783, 'reserved_z0': 9829, 'voxel_um': 9.362},
    '20250521135224': {'scroll': 'PHerc0800', 'Z': 24298, 'Y': 9867, 'X': 9867, 'reserved_z0': 16198, 'voxel_um': 8.64},
    '20250821151723': {'scroll': 'PHerc0813', 'Z': 16993, 'Y': 7947, 'X': 7947, 'reserved_z0': 11328, 'voxel_um': 9.362},
    '20250821151701': {'scroll': 'PHerc0826', 'Z': 16920, 'Y': 8169, 'X': 8169, 'reserved_z0': 11280, 'voxel_um': 9.362},
    '20250820131727': {'scroll': 'PHerc1203', 'Z': 18977, 'Y': 6844, 'X': 6844, 'reserved_z0': 12651, 'voxel_um': 9.362},
    '20250521120456': {'scroll': 'PHerc1218', 'Z': 23247, 'Y': 7593, 'X': 7593, 'reserved_z0': 15498, 'voxel_um': 8.64},
    '20250521151220': {'scroll': 'PHerc1447', 'Z': 24297, 'Y': 8343, 'X': 8343, 'reserved_z0': 16198, 'voxel_um': 8.64},
    '20250821151648': {'scroll': 'PHerc1545', 'Z': 20961, 'Y': 7506, 'X': 7506, 'reserved_z0': 13974, 'voxel_um': 9.362},
}

# Same physical region as a listed scan: blocked entirely until registration is verified.
BLOCKED_ENTIRELY = {
    "20261202110721": ("PHerc0125", "newer scan of PHerc0125 20250821151825, same physical region"),
    "20260319130212": ("PHerc1203", "2.403 um scan of PHerc1203, other scan of a GP scroll"),
}

GP_SCROLLS = {
    "PHerc0125": "20250821151825", "PHerc0191": "20250821151635", "PHerc0211": "20250821151803",
    "PHerc0257": "20250821151750", "PHerc0268": "20251110183117", "PHerc0358": "20250821151737",
    "PHerc0800": "20250521135224", "PHerc0813": "20250821151723", "PHerc0826": "20250821151701",
    "PHerc1203": "20250820131727", "PHerc1218": "20250521120456", "PHerc1447": "20250521151220",
    "PHerc1545": "20250821151648",
}
_VOL_TO_SCROLL = {v: s for s, v in GP_SCROLLS.items()}


class ReservedRegionError(RuntimeError):
    pass


def _norm_scroll(s):
    m = re.search(r"PHerc[_ -]?(\d{1,4})", s, re.I)
    return f"PHerc{int(m.group(1)):04d}" if m else None


def _resolve(name):
    """Return (scroll, volume_id) for a scroll name, volume id, or path/URL containing them."""
    vols = re.findall(r"(?<!\d)(\d{14})(?!\d)", str(name))
    scroll = _norm_scroll(str(name))
    vol = vols[0] if vols else None
    if vol is None and scroll in GP_SCROLLS:
        vol = GP_SCROLLS[scroll]
    if scroll is None and vol in _VOL_TO_SCROLL:
        scroll = _VOL_TO_SCROLL[vol]
    if scroll is None and vol in BLOCKED_ENTIRELY:
        scroll = BLOCKED_ENTIRELY[vol][0]
    return scroll, vol


def check(volume_or_scroll, z0, z1, level=0):
    """Raise ReservedRegionError if [z0, z1) at `level` touches a reserved region. Returns True if clear."""
    z0, z1 = int(z0) * (2 ** level), int(z1) * (2 ** level)
    if z1 <= z0:
        raise ValueError(f"empty or inverted z range [{z0},{z1})")
    scroll, vol = _resolve(volume_or_scroll)
    if vol in BLOCKED_ENTIRELY:
        raise ReservedRegionError(f"{volume_or_scroll}: {BLOCKED_ENTIRELY[vol][1]} -> blocked entirely")
    if vol in TABLE:
        r0 = TABLE[vol]["reserved_z0"]
        if z1 > r0:
            raise ReservedRegionError(
                f"{volume_or_scroll}: z[{z0},{z1}) overlaps reserved z[{r0},{TABLE[vol]['Z']}) "
                f"of {TABLE[vol]['scroll']} {vol}")
        return True
    if vol in _VOL_TO_SCROLL:
        raise ReservedRegionError(f"{volume_or_scroll}: GP scan {vol} has no verified z size -> blocked entirely")
    if scroll in GP_SCROLLS:
        raise ReservedRegionError(
            f"{volume_or_scroll}: unknown/other scan ({vol}) of GP scroll {scroll} -> blocked entirely")
    return True


def _get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _list_volumes(scroll):
    with urllib.request.urlopen(f"{BASE}/?list-type=2&prefix={scroll}/volumes/&delimiter=/", timeout=30) as r:
        xml = r.read().decode()
    return [p.split("/")[2] for p in re.findall(r"<Prefix>([^<]*)</Prefix>", xml) if p.count("/") == 3]


def _meta(scroll, vdir):
    """Metadata only: axes + level-0 shape. Supports zarr v2 (.zattrs + 0/.zarray) and v3 (zarr.json)."""
    root = f"{BASE}/{scroll}/volumes/{vdir}"
    try:
        za = _get_json(f"{root}/.zattrs")
        ms = za["multiscales"][0]
        shape = _get_json(f"{root}/{ms['datasets'][0]['path']}/.zarray")["shape"]
    except Exception:
        zj = _get_json(f"{root}/zarr.json")
        attrs = zj.get("attributes", {})
        ms = attrs.get("ome", attrs).get("multiscales")[0]
        shape = _get_json(f"{root}/{ms['datasets'][0]['path']}/zarr.json")["shape"]
    axes = [a["name"] if isinstance(a, dict) else a for a in ms["axes"]]
    return axes, shape


def refresh(write=False):
    rows, ok = {}, True
    for scroll, vol in GP_SCROLLS.items():
        for vdir in _list_volumes(scroll):
            if not vdir.startswith(vol):
                other = vdir[:14]
                if other not in BLOCKED_ENTIRELY:
                    print(f"WARNING new other scan {scroll} {vdir}: blocked entirely by default (not in table)")
                continue
            axes, shape = _meta(scroll, vdir)
            if axes != ["z", "y", "x"]:
                raise SystemExit(f"{vdir}: axis order {axes} is not z,y,x")
            Z = int(shape[0])
            row = dict(scroll=scroll, Z=Z, Y=int(shape[1]), X=int(shape[2]), reserved_z0=(2 * Z) // 3,
                       voxel_um=float(re.search(r"-([\d.]+)um", vdir).group(1)))
            if vol in rows and (rows[vol]["Z"], rows[vol]["Y"], rows[vol]["X"]) != (row["Z"], row["Y"], row["X"]):
                raise SystemExit(f"{vdir}: shape {shape} differs from sibling encoding {rows[vol]}")
            rows.setdefault(vol, row)
            print(f"{scroll} {vdir} axes={axes} shape={shape}")
    for vol, r in rows.items():
        t = TABLE.get(vol)
        if t and t != r:
            ok = False
            print(f"MISMATCH {vol}: table={t} live={r}")
    if write:
        src = open(__file__).read()
        body = "".join(f"    {v!r}: {r!r},\n" for v, r in rows.items())
        src = re.sub(r"TABLE = \{\n.*?\n\}", "TABLE = {\n" + body + "}", src, count=1, flags=re.S)
        open(__file__, "w").write(src)
        print("table written")
    return ok


def print_table():
    print("| Scroll | Volume | voxel um | z size | Reserved z (top third) |")
    print("|---|---|---|---|---|")
    for vol, r in TABLE.items():
        print(f"| {r['scroll']} | {vol} | {r['voxel_um']} | {r['Z']} | {r['reserved_z0']}–{r['Z'] - 1} |")
    for vol, (s, why) in BLOCKED_ENTIRELY.items():
        print(f"| {s} | {vol} | | | blocked entirely ({why}) |")


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "table":
        print_table()
        return 0
    if argv[0] == "refresh":
        return 0 if refresh(write="--write" in argv) else 1
    if argv[0] == "check":
        lvl = int(argv[argv.index("--level") + 1]) if "--level" in argv else 0
        try:
            check(argv[1], argv[2], argv[3], level=lvl)
        except ReservedRegionError as e:
            print(f"BLOCKED: {e}")
            return 2
        print("OK: clear of every reserved region")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
