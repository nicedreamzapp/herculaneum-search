"""The frozen per-crop pipeline. One 256^3 uint8 CT crop + the scroll centre (y, x) -> ink on recto voxels.

  CT -> recto surface band = mean(atlas-mini-h, m7 nnU-Net) with atlas normals oriented to the scroll centre
     -> sheets (band cutoff 0.35) -> 17 layers along each sheet normal, sheet zoomed 1.18x in-plane
     -> argus-v3 2.5D reader (robust-MAD per window, h-flip TTA) -> written back onto the recto slab in 3D.

Settings are fixed (BAND=0.35, SCALE=1.18 at 9.366 um, M7 mode avg, no TTA on m7, released argus-v3 weights).
SCALE follows the voxel size (set_scale; 1.18 * voxel_um / 9.366, so the reader always sees 7.937 um pixels). Code is the
frozen research code: incrop-3d-ink incrop_3d_ink.py @ 1d6c2bb2 (MIT; functions copied unchanged) plus the
runs/m7/incrop_m7.py overrides (m7 band, argus reader), restated without environment variables.
Nothing outside the crop is read; the only outside input is the scroll centre.
"""
from __future__ import annotations

import heapq
import json
import time

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from . import _vendor  # noqa: F401  (puts the vendored dinovol_2 on sys.path)
from .argus import load_whitelisted_25d_reader, robust_mad_normalize_slab

SIDE = 256
PATCH = 384
LAYERS = np.arange(-8, 9)
MIN_AREA = 3000
BAND = 0.35  # frozen: surface probability cutoff (incrop default 0.5)
LINK = 1.2
SLAB = np.arange(-1, 2.01, 0.5)
SCALE = 1.18  # frozen at 9.366 um: in-plane zoom of each sheet before the reader (see set_scale)
M7_WIN, M7_STEP = 192, 64
dev = torch.device("cpu")
PRECISION = "fp32"
_ticks = 0
PRECISIONS = ("fp32", "fp16", "bf16", "tf32")
_AMP_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}


def set_device(name: str) -> torch.device:
    global dev
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but no CUDA GPU is available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps was requested, but MPS is not available")
    dev = torch.device(name)
    if dev.type == "cuda":  # full fp32 on CUDA: no TF32 in matmuls or convolutions, so results match MPS/CPU
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return dev


def set_precision(name: str = "auto") -> str:
    """Model precision (call after set_device). fp32: full fp32 everywhere (the reference, bit-identical to earlier
    ink3d). fp16 / bf16: torch.autocast around the three model forwards only (atlas, m7, argus), so convolutions and
    matmuls run in half precision while softmax/sigmoid, blending, sheet splitting and splatting stay fp32. tf32: fp32
    weights with TF32 tensor-core matmuls/convolutions (CUDA only). auto: fp16 on CUDA and MPS, fp32 on CPU."""
    global PRECISION
    if name == "auto":
        name = "fp32" if dev.type == "cpu" else "fp16"
    if name not in PRECISIONS:
        raise SystemExit(f"--precision must be one of {', '.join(PRECISIONS)} or auto, not {name!r}")
    if name == "tf32":
        if dev.type != "cuda":
            raise SystemExit("--precision tf32 needs a CUDA GPU (use fp16 or fp32 on MPS/CPU)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    PRECISION = name
    return name


def amp_ctx(device_type=None):
    """Autocast context for a model forward: enabled only for --precision fp16/bf16, otherwise explicitly off."""
    device_type = device_type or dev.type
    if PRECISION in _AMP_DTYPE:
        return torch.autocast(device_type, dtype=_AMP_DTYPE[PRECISION])
    return torch.autocast(device_type, enabled=False)


def set_scale(voxel_um: float) -> float:
    """Reader zoom for this scan's voxel size: 1.18 * voxel_um / 9.366 (exactly 1.18 on PHerc0841)."""
    global SCALE
    from .volume import reader_scale

    SCALE = reader_scale(voxel_um)
    return SCALE


def settings() -> dict:
    """Every setting that changes a crop's output (used for the crop cache key and the output metadata)."""
    return dict(SIDE=SIDE, PATCH=PATCH, LAYERS=LAYERS.tolist(), MIN_AREA=MIN_AREA, BAND=BAND, LINK=LINK,
                SLAB=SLAB.tolist(), SCALE=repr(SCALE), M7=[M7_WIN, M7_STEP, "avg"], reader="argus-v3 hflip TTA",
                precision=PRECISION)


def breathe():
    """Drain the GPU queue every third sub-window (keeps Windows/WSL drivers from resetting); no effect on results."""
    global _ticks
    _ticks += 1
    if dev.type == "cuda" and _ticks % 3 == 0:
        torch.cuda.synchronize()
        time.sleep(0.04)


# ---------------------------------------------------------------- models


def load_surface_model(weights, backbone):
    """atlas-mini-h-allowed on the DINOvol teacher backbone (incrop load_surface_model)."""
    from safetensors.torch import load_file

    from ._vendor.atlas_mini_h import AtlasMiniH

    model = AtlasMiniH(load_base_backbone=False)
    model.backbone.load_state_dict(torch.load(backbone, weights_only=True), strict=True)
    missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
    if unexpected or any(k.startswith("decoder.") for k in missing):
        raise ValueError(f"surface weights do not fit: missing {missing}, unexpected {unexpected}")
    return model.eval().to(dev)


def load_m7(folder):
    """m7 = scrollprize/surface_m7_nnunet, nnU-Net v2 ResEnc-L 3d_fullres (incrop_m7 load_m7)."""
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    from safetensors.torch import load_file

    from .weights import M7_SAFETENSORS

    plans = json.loads((folder / "m7/plans.json").read_text())
    cfg = plans["configurations"]["3d_fullres"]
    assert cfg["patch_size"] == [M7_WIN] * 3, cfg["patch_size"]
    kw = dict(cfg["architecture"]["arch_kwargs"])
    kw.update(conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, dropout_op=None, nonlin=torch.nn.LeakyReLU)
    net = ResidualEncoderUNet(input_channels=1, num_classes=2, deep_supervision=False, **kw)
    net.load_state_dict(load_file(str(folder / M7_SAFETENSORS)), strict=True)
    p = plans["foreground_intensity_properties_per_channel"]["0"]
    net.norm = (float(p["percentile_00_5"]), float(p["percentile_99_5"]), float(p["mean"]), float(p["std"]))
    return net.eval().to(dev)


def load_models(folder):
    from .weights import BACKBONE

    return dict(
        atlas=load_surface_model(folder / "atlas-mini-h.safetensors", folder / BACKBONE),
        m7=load_m7(folder),
        argus=load_whitelisted_25d_reader(folder / "argus-v3.pth", device=dev),
    )


# ---------------------------------------------------------------- surface (incrop, unchanged)


def sample(volume, points):
    """Trilinear sample of a (K,) Z, Y, X tensor at (..., 3) zyx points; zero outside the cube."""
    vol = volume if volume.ndim == 4 else volume[None]
    size = torch.tensor(vol.shape[1:], device=dev, dtype=torch.float32)
    grid = (2 * points / (size - 1) - 1).flip(-1)
    out = F.grid_sample(vol[None].float(), grid.reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros")
    out = out[0].reshape(vol.shape[0], *points.shape[:-1])
    out = out * ((points >= 0) & (points <= size - 1)).all(-1)
    return out if volume.ndim == 4 else out[0]


@torch.inference_mode()
def predict_surface_atlas(model, ct, to_centre, origin=None, cache=None):
    """Recto surface probability and unit normal (zyx, pointing to the scroll centre); 27 windows one at a time.
    With a reuse.WindowCache and the crop origin, a window already computed for a neighbouring crop (same voxels) is
    taken from the cache instead of being recomputed; the result is identical."""
    from ._vendor.atlas_mini_h import predict
    from .reuse import window_key

    band_sum = torch.zeros(SIDE, SIDE, SIDE, device=dev)
    weight_sum = torch.zeros_like(band_sum)
    normal_sum = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    ramp = torch.from_numpy(np.maximum(np.hanning(128), 0.05).astype(np.float32)).to(dev)
    weight = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None]
    raw = ct.cpu().numpy().astype(np.uint8)
    for corner in np.ndindex(3, 3, 3):
        win = tuple(slice(64 * a, 64 * a + 128) for a in corner)
        key = window_key(origin, corner) if cache is not None else None
        res = cache.get(key, raw[win]) if cache is not None else None
        if res is None:
            res = predict(model, raw[win])
            if cache is not None:
                cache.put(key, raw[win], res)
        band, normal = res
        band = torch.from_numpy(band).to(dev)
        normal = torch.from_numpy(normal[::-1].copy()).to(dev)  # xyz -> zyx
        inward = (normal * to_centre[(slice(None), *win)]).sum(0)
        normal = normal * torch.where(inward < 0, -1.0, 1.0)
        band_sum[win] += band * weight
        normal_sum[(slice(None), *win)] += normal * band * weight
        weight_sum[win] += weight
        breathe()
    return band_sum / weight_sum, F.normalize(normal_sum, dim=0)


def _gauss_weight():
    """nnU-Net's sliding-window weight: Gaussian, sigma = patch/8, floored at its smallest non-zero value."""
    c = np.zeros((M7_WIN,) * 3, np.float32)
    c[(M7_WIN // 2,) * 3] = 1
    g = ndi.gaussian_filter(c, M7_WIN / 8, mode="constant")
    g = g / g.max()
    g[g == 0] = g[g > 0].min()
    return torch.from_numpy(g).to(dev)


def _m7_forward(net, patch, tries: int = 6):
    """m7 logits for one window. On MPS the nnU-Net forward is occasionally wrong (found 12/19: the same window gives
    logits up to 0.54 apart on a few repeats out of many, enough to move tens of mask voxels in a crop), so on MPS each
    window is run until two passes agree bit for bit; that agreed result is the one every clean run produces."""
    if dev.type != "mps":
        with amp_ctx():
            return net(patch).float()
    seen = []
    for _ in range(tries):
        with amp_ctx():
            out = net(patch).float()
        torch.mps.synchronize()
        for old in seen:
            if torch.equal(old, out):
                return out
        seen.append(out)
    raise RuntimeError(f"m7 gave {tries} different results for the same window on MPS; rerun with --device cpu")


_M7_ZERO: dict = {}


@torch.inference_mode()
def m7_prob(net, ct):
    """m7 surface probability on one cube: 8 windows of 192^3 at step 64, Gaussian-blended, softmax channel 1."""
    lo, hi, mean, std = net.norm
    x = ((ct.float().clamp(lo, hi) - mean) / std)[None, None]
    size = x.shape[-1]
    starts = sorted({min(s, size - M7_WIN) for s in range(0, size - M7_WIN + M7_STEP, M7_STEP)})
    w = _gauss_weight()
    acc = torch.zeros(size, size, size, device=dev)
    wsum = torch.zeros_like(acc)
    for z in starts:
        for y in starts:
            for xx in starts:
                sl = (slice(z, z + M7_WIN), slice(y, y + M7_WIN), slice(xx, xx + M7_WIN))
                if not ct[sl].any():  # all-zero window (outside the scroll mask): one fixed result, computed once
                    if _M7_ZERO.get(id(net)) is None:
                        _M7_ZERO[id(net)] = torch.softmax(_m7_forward(net, x[(slice(None), slice(None), *sl)]), 1)[0, 1]
                    p = _M7_ZERO[id(net)]
                else:
                    patch = x[(slice(None), slice(None), *sl)]
                    p = torch.softmax(_m7_forward(net, patch), 1)[0, 1]
                acc[sl] += p * w
                wsum[sl] += w
                breathe()
    return acc / wsum


def predict_surface(models, ct, to_centre, origin=None, cache=None):
    """Frozen M7_MODE=avg: band = mean(m7, atlas), normals = atlas."""
    band_atlas, normal = predict_surface_atlas(models["atlas"], ct, to_centre, origin, cache)
    band_m7 = m7_prob(models["m7"], ct)
    return 0.5 * (band_m7 + band_atlas), normal


@nb.njit(cache=True)
def link(height, peak, slope_r, slope_c, count, step, tol):
    """Grow sheets over columns, strongest peaks first. A neighbour joins if its height fits the local slope."""
    rows, cols, depth = height.shape
    label = -np.ones((rows, cols, depth), np.int32)
    order = np.argsort(-peak.ravel())
    current = 0
    taken = -np.ones((rows, cols), np.int32)
    for s in order:
        if peak.ravel()[s] <= 0:
            break
        r, c, k = s // (cols * depth), (s // depth) % cols, s % depth
        if label[r, c, k] >= 0:
            continue
        heap = [(0.0, r, c, k)]
        while heap:
            _, r, c, k = heapq.heappop(heap)
            if label[r, c, k] >= 0 or taken[r, c] == current:
                continue
            label[r, c, k] = current
            taken[r, c] = current
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = r + dr, c + dc
                if a < 0 or b < 0 or a >= rows or b >= cols or taken[a, b] == current:
                    continue
                for j in range(count[a, b]):
                    if label[a, b, j] >= 0:
                        continue
                    rise_r = dr * (slope_r[r, c, k] + slope_r[a, b, j])
                    rise_c = dc * (slope_c[r, c, k] + slope_c[a, b, j])
                    slope = 0.5 * (rise_r + rise_c)
                    miss = abs(height[a, b, j] - height[r, c, k] - slope * step)
                    if miss < tol:
                        heapq.heappush(heap, (miss, a, b, j))
        current += 1
    return label, current


@torch.inference_mode()
def split_sheets(band, normal):
    """Split the surface band into sheets: points, recto normals, valid mask, each (sheets, 384, 384), or None."""
    if not (band > BAND).any():
        return None
    up = F.normalize(normal[:, band > BAND].mean(1), dim=0)
    z = torch.tensor([1.0, 0, 0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(PATCH) - (PATCH - 1) / 2).float().to(dev)
    mid, step = (SIDE - 1) / 2, 2
    heights = torch.arange(-200.0, 201.0, device=dev)
    n_h = len(heights)

    coarse = grid[::step] + 0.5
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col
    column = torch.stack([sample(band, base + h * up) for h in heights], -1)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), 3, 1, 1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), 7, 1, 3).reshape(column.shape)
    is_peak = (column == highest) & (column > BAND * 0.8)
    is_peak[..., [0, -1]] = False
    value, idx = torch.topk(column * is_peak, 24, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    offset = (0.5 * (before - after) / (before - 2 * value + after).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    height = heights[idx] + offset

    local = sample(normal, base[:, :, None] + height[..., None] * up)
    along = (local * up[:, None, None, None]).sum(0).clamp(min=0.2)
    slope_r = -(local * d_row[:, None, None, None]).sum(0) / along
    slope_c = -(local * d_col[:, None, None, None]).sum(0) / along
    arrays = [t.cpu().numpy().astype(np.float32) for t in (height, value, slope_r, slope_c)]
    label, _ = link(*arrays, (value > 0).sum(-1).cpu().numpy(), float(step), LINK)
    height = height.cpu().numpy()

    points, normals, masks = [], [], []
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    for sheet in ids[sizes * step * step >= MIN_AREA]:
        hit = label == sheet
        found = hit.any(-1)
        h = np.where(hit, height, 0).sum(-1)
        weight = ndi.gaussian_filter(found.astype(np.float32), 2)
        smooth = ndi.gaussian_filter(h * found, 2) / np.maximum(weight, 1e-3)
        filled = ndi.binary_closing(np.pad(found, 4), iterations=3)[4:-4, 4:-4] & (weight > 0.15)
        smooth = torch.from_numpy(smooth[None, None]).float().to(dev)
        smooth = F.interpolate(smooth, size=(PATCH, PATCH), mode="bilinear", align_corners=False)[0, 0]
        mask = torch.from_numpy(filled[None, None].astype(np.float32)).to(dev)
        mask = F.interpolate(mask, size=(PATCH, PATCH), mode="nearest")[0, 0] > 0
        g_row, g_col = torch.gradient(smooth, dim=0)[0], torch.gradient(smooth, dim=1)[0]
        pts = mid + grid[:, None, None] * d_row + grid[None, :, None] * d_col + smooth[..., None] * up
        nrm = F.normalize(up - g_row[..., None] * d_row - g_col[..., None] * d_col, dim=-1)
        mask &= ((pts >= 0) & (pts <= SIDE - 1)).all(-1)
        points.append(pts)
        normals.append(nrm)
        masks.append(mask)
    return (torch.stack(points), torch.stack(normals), torch.stack(masks)) if points else None


# ---------------------------------------------------------------- ink


def patch_starts(length):
    if length <= PATCH:
        return [-(PATCH - length) // 2]
    return sorted({*range(0, length - PATCH, 128), length - PATCH})


@torch.inference_mode()
def read_ink_argus(argus, ct, points, normals, mask):
    """argus-v3 on 384x384 windows of the 17-layer stack, Hann-blended, robust-MAD normalized, h-flip TTA."""
    count, height, width = mask.shape
    P = PATCH
    out = torch.zeros(count, height, width, device=dev)
    weight = torch.zeros_like(out)
    hann = torch.hann_window(P + 2, periodic=False, device=dev)[1:-1]
    window = torch.outer(hann, hann).clamp(min=1e-3)
    for k in range(count):
        stack = torch.stack([sample(ct, points[k] + float(layer) * normals[k]) for layer in LAYERS]).round() * mask[k]
        # windows are cut and normalized on the CPU from one copy of the sheet (same values as cutting them on the
        # GPU), so the CPU work of the next window overlaps the GPU forward of this one
        stack_np, mask_np = stack.cpu().numpy(), mask[k].cpu().numpy()
        for a in patch_starts(height):
            for b in patch_starts(width):
                y0, x0, y1, x1 = max(a, 0), max(b, 0), min(a + P, height), min(b + P, width)
                if not mask_np[y0:y1, x0:x1].any():
                    continue
                inner = np.s_[y0 - a : y1 - a, x0 - b : x1 - b]
                patch = np.zeros((len(LAYERS), P, P), np.float32)
                valid = np.zeros((P, P), bool)
                patch[(slice(None), *inner)] = stack_np[:, y0:y1, x0:x1]
                valid[inner] = mask_np[y0:y1, x0:x1]
                x = robust_mad_normalize_slab(patch, valid)
                x = torch.from_numpy(x)[None, None].to(dev)
                with amp_ctx():
                    lo = argus(x).float()
                    lf = argus(torch.flip(x, dims=(-1,))).float()
                prob = torch.sigmoid(0.5 * (lo[0, 0] + torch.flip(lf[0, 0], dims=(-1,))).float())
                out[k, y0:y1, x0:x1] += (prob * window)[inner]
                weight[k, y0:y1, x0:x1] += window[inner]
                breathe()
    return out / weight.clamp(min=1e-9)


@torch.inference_mode()
def read_ink(argus, ct, points, normals, mask):
    """SCALE (1.18 at 9.366 um): zoom each sheet in-plane, read, area-downsample back to the 384x384 sheet grid."""
    c0, h0, w0 = mask.shape
    hs, ws = int(round(h0 * SCALE)), int(round(w0 * SCALE))
    pts_s = F.interpolate(points.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
    nrm_s = F.normalize(F.interpolate(normals.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=True), dim=1).permute(0, 2, 3, 1)
    msk_s = F.interpolate(mask[:, None].float(), size=(hs, ws), mode="nearest")[:, 0] > 0
    big = read_ink_argus(argus, ct, pts_s, nrm_s, msk_s)
    return F.interpolate(big[:, None].cpu(), size=(h0, w0), mode="area")[:, 0].to(dev)


def splat(prob, points, normals, mask):
    """Write ink onto the recto slab. Returns summed values and weights, each SIDE^3."""
    value = torch.zeros(SIDE**3, device=dev)
    weight = torch.zeros_like(value)
    p, n, v = points[mask], normals[mask], prob[mask]
    stride = torch.tensor([SIDE * SIDE, SIDE, 1], device=dev)
    for depth in SLAB:
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for corner in np.ndindex(2, 2, 2):
            corner = torch.tensor(corner, device=dev)
            i = (low + corner).long()
            w = torch.where(corner == 1, frac, 1 - frac).prod(-1)
            inside = ((i >= 0) & (i < SIDE)).all(-1)
            j = (i[inside] * stride).sum(-1)
            value.index_add_(0, j, w[inside] * v[inside])
            weight.index_add_(0, j, w[inside])
    return value.view(SIDE, SIDE, SIDE), weight.view(SIDE, SIDE, SIDE)


def pack(value, weight):
    m = weight > 0.05
    return dict(mask_bits=np.packbits(m.cpu().numpy()), values=(value[m] / weight[m]).cpu().numpy())


def process_crop(models, raw, origin, centre_yx, cache=None):
    """One 256^3 uint8 crop -> {sheets, mask_bits, values} (same file format as the frozen runs).
    centre_yx: the scroll centre, either one (y, x) for the whole crop or two arrays of SIDE values (one per z slice).
    cache: optional reuse.WindowCache shared across the crops of a run (exact reuse of atlas windows)."""
    if raw.dtype != np.uint8:
        raise TypeError(f"process_crop needs uint8 voxels, got {raw.dtype} (convert with volume.Intensity first)")
    ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
    axis = torch.arange(SIDE, device=dev).float()
    to_centre = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    cy, cx = (np.broadcast_to(np.asarray(c, np.float64), (SIDE,)) for c in centre_yx)
    # per z slice: (centre - origin) is formed in float64 and rounded once to float32, as the frozen scalar code did
    dy = torch.from_numpy((cy - float(origin[1])).astype(np.float32)).to(dev)
    dx = torch.from_numpy((cx - float(origin[2])).astype(np.float32)).to(dev)
    to_centre[1] = dy[:, None, None] - axis[None, :, None]
    to_centre[2] = dx[:, None, None] - axis[None, None, :]
    sheets = split_sheets(*predict_surface(models, ct, to_centre, origin, cache))
    if sheets is None:
        return dict(sheets=np.array(0))
    return dict(sheets=np.array(len(sheets[0])), **pack(*splat(read_ink(models["argus"], ct, *sheets), *sheets)))


def unpack(z):
    """(mask, ink) dense SIDE^3 arrays from a crop file's arrays, or None if the crop held no sheet."""
    if "values" not in z:
        return None
    mask = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
    ink = np.zeros((SIDE,) * 3, np.float32)
    ink[mask] = z["values"]
    return mask, ink
