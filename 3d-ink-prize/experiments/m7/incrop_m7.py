#!/usr/bin/env python3
"""incrop with the organisers' m7 surface model (scrollprize/surface_m7_nnunet). Same CLI as incrop_3d_ink.py.

m7 is the nnU-Net v2 ResEnc-L 3d_fullres model from the 1st-place Kaggle Surface Detection solution, released by
scrollprize under Apache-2.0. Inside each 256^3 crop it runs on 192^3 windows (its training patch), 8 windows at step
64, blended with nnU-Net's Gaussian weight, softmax channel 1 = surface probability.

Input scaling is the model's own CTNormalization from plans.json: clip the uint8 CT to [0, 212] (its 0.5 / 99.5
percentiles), then (x - 87.544) / 47.744. nnU-Net spacing is 1.0, so no resampling by default; M7_ZOOM=1.18 would
resize the crop to ~7.9 um before m7 and back afterwards (off unless set).

Normals: always atlas-mini-h's, from the original ic.predict_surface, already flipped toward the scroll centre with
to_centre. Reason: incrop only needs normals for one mean "up" direction per cube and local slopes for linking, atlas
normals are trained for exactly that and already carry the inward orientation; a structure tensor of a thin m7 band
would add a smoothing scale to tune and a sign to fix for no clear gain.

M7_MODE=m7   band = m7 probability, normals = atlas
M7_MODE=avg  band = mean(m7, atlas), normals = atlas
M7_TTA=1     add nnU-Net's 7 mirror flips (8x slower; default off)
"""
import hashlib, json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path.home() / "vesuvius-3d-ink"
INCROP = ROOT / "repos/incrop-3d-ink"
sys.path.insert(0, str(INCROP))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import incrop_3d_ink as ic  # noqa: E402

MODE = os.environ.get("M7_MODE", "m7")
if MODE not in ("m7", "avg"):
    raise SystemExit(f"M7_MODE must be m7 or avg, not {MODE}")
TTA = os.environ.get("M7_TTA", "0") == "1"
ZOOM = float(os.environ.get("M7_ZOOM", "1.0"))
M7_DIR = Path(os.environ.get("M7_DIR", ROOT / "weights/m7"))
CKPT_SHA = "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e"  # rev cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20
WIN, STEP = 192, 64
_orig = ic.predict_surface
_net = None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _weights():
    """State dict as safetensors. The first call unpickles the pinned checkpoint (sha256 checked) and saves only the
    network weights, so every later run loads tensors without pickle."""
    from safetensors.torch import load_file, save_file
    st = M7_DIR / "m7_network.safetensors"
    if not st.is_file():
        ck = M7_DIR / "fold_0/checkpoint_best.pth"
        if _sha256(ck) != CKPT_SHA:
            raise SystemExit(f"{ck} does not match the pinned sha256")
        sd = torch.load(ck, map_location="cpu", weights_only=False)["network_weights"]
        save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, str(st))
    return load_file(str(st))


def load_m7():
    global _net
    if _net is None:
        from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
        plans = json.loads((M7_DIR / "plans.json").read_text())
        cfg = plans["configurations"]["3d_fullres"]
        assert cfg["patch_size"] == [WIN] * 3, cfg["patch_size"]
        kw = dict(cfg["architecture"]["arch_kwargs"])
        kw.update(conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, dropout_op=None, nonlin=torch.nn.LeakyReLU)
        net = ResidualEncoderUNet(input_channels=1, num_classes=2, deep_supervision=False, **kw)
        net.load_state_dict(_weights(), strict=True)
        p = plans["foreground_intensity_properties_per_channel"]["0"]
        net.norm = (float(p["percentile_00_5"]), float(p["percentile_99_5"]), float(p["mean"]), float(p["std"]))
        _net = net.eval().to(ic.dev)
    return _net


def _gauss_weight():
    """nnU-Net's sliding-window weight: Gaussian, sigma = patch/8, floored at its smallest non-zero value."""
    c = np.zeros((WIN,) * 3, np.float32)
    c[(WIN // 2,) * 3] = 1
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(c, WIN / 8, mode="constant")
    g = g / g.max()
    g[g == 0] = g[g > 0].min()
    return torch.from_numpy(g).to(ic.dev)


@torch.inference_mode()
def m7_prob(ct):
    """m7 surface probability on one cube (SIDE^3 float tensor of uint8 values)."""
    net = load_m7()
    lo, hi, mean, std = net.norm
    x = ((ct.float().clamp(lo, hi) - mean) / std)[None, None]
    if ZOOM != 1.0:
        x = F.interpolate(x, scale_factor=ZOOM, mode="trilinear", align_corners=False)
    size = x.shape[-1]
    starts = sorted({min(s, size - WIN) for s in range(0, size - WIN + STEP, STEP)})
    w = _gauss_weight()
    acc = torch.zeros(size, size, size, device=ic.dev)
    wsum = torch.zeros_like(acc)
    flips = [()] + ([(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)] if TTA else [])
    for z in starts:
        for y in starts:
            for xx in starts:
                sl = (slice(z, z + WIN), slice(y, y + WIN), slice(xx, xx + WIN))
                patch = x[(slice(None), slice(None), *sl)]
                p = 0
                for f in flips:
                    q = torch.softmax(net(patch.flip(f) if f else patch).float(), 1)[0, 1]
                    p = p + (q.flip([d - 2 for d in f]) if f else q)
                acc[sl] += p / len(flips) * w
                wsum[sl] += w
                ic.breathe()
    prob = acc / wsum
    if ZOOM != 1.0:
        prob = F.interpolate(prob[None, None], size=(ic.SIDE,) * 3, mode="trilinear", align_corners=False)[0, 0]
    return prob


def predict_m7(model, ct, to_centre):
    band_atlas, normal = _orig(model, ct, to_centre)  # atlas normals, already oriented to the scroll centre
    band_m7 = m7_prob(ct)
    band = band_m7 if MODE == "m7" else 0.5 * (band_m7 + band_atlas)
    return band, normal


ic.predict_surface = predict_m7
if os.environ.get("BAND"):
    ic.BAND = float(os.environ["BAND"])  # sheet cutoff override (default 0.5)

# READER=argus: swap incrop's reader-v3 for recto-stos's argus-v3, loaded and normalized recto's way
# (robust MAD per 17-layer window, logits -> sigmoid, h-flip TTA). Same sheets, same splat.
if os.environ.get("READER") == "argus":
    sys.path.insert(0, str(Path.home() / "vesuvius-3d-ink/repos/vesuvius-3d-recto-stos/src"))
    from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader, robust_mad_normalize_slab
    _ARGUS = None

    @torch.inference_mode()
    def read_ink_argus(reader, ct, points, normals, mask):
        global _ARGUS
        if _ARGUS is None:  # load after main() has picked the device
            _ARGUS = load_whitelisted_25d_reader(str(Path.home() / "vesuvius-3d-ink/weights/readers/argus-v3.pth"), device=ic.dev)[0].eval()
            if os.environ.get("ARGUS_CKPT"):  # fine-tuned weights on top of argus-v3's architecture
                _sd = torch.load(os.environ["ARGUS_CKPT"], map_location="cpu", weights_only=False)["model"]
                _ARGUS.load_state_dict(_sd, strict=True)
                _ARGUS.to(ic.dev).eval()
        SC = float(os.environ.get("SCALE", "1.0"))  # in-plane zoom before reading
        if SC != 1.0:
            c0, h0, w0 = mask.shape
            hs, ws = int(round(h0 * SC)), int(round(w0 * SC))
            pts_s = F.interpolate(points.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            nrm_s = F.normalize(F.interpolate(normals.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=True), dim=1).permute(0, 2, 3, 1)
            msk_s = F.interpolate(mask[:, None].float(), size=(hs, ws), mode="nearest")[:, 0] > 0
            os.environ["SCALE"] = "1.0"
            try:
                big = read_ink_argus(reader, ct, pts_s, nrm_s, msk_s)
            finally:
                os.environ["SCALE"] = str(SC)
            return F.interpolate(big[:, None].cpu(), size=(h0, w0), mode="area")[:, 0].to(ic.dev)
        count, height, width = mask.shape
        P = ic.PATCH
        out = torch.zeros(count, height, width, device=ic.dev)
        weight = torch.zeros_like(out)
        hann = torch.hann_window(P + 2, periodic=False, device=ic.dev)[1:-1]
        window = torch.outer(hann, hann).clamp(min=1e-3)
        for k in range(count):
            stack = torch.stack([ic.sample(ct, points[k] + float(layer) * normals[k]) for layer in ic.LAYERS]).round() * mask[k]
            for a in ic.patch_starts(height):
                for b in ic.patch_starts(width):
                    y0, x0, y1, x1 = max(a, 0), max(b, 0), min(a + P, height), min(b + P, width)
                    if not mask[k, y0:y1, x0:x1].any():
                        continue
                    inner = np.s_[y0 - a : y1 - a, x0 - b : x1 - b]
                    patch = torch.zeros(len(ic.LAYERS), P, P, device=ic.dev)
                    valid = torch.zeros(P, P, dtype=torch.bool, device=ic.dev)
                    patch[(slice(None), *inner)] = stack[:, y0:y1, x0:x1]
                    valid[inner] = mask[k, y0:y1, x0:x1]
                    x = robust_mad_normalize_slab(patch.cpu().numpy(), valid.cpu().numpy())
                    x = torch.from_numpy(x)[None, None].to(ic.dev)
                    lo = _ARGUS(x); lo = lo["ink"] if isinstance(lo, dict) else lo
                    lf = _ARGUS(torch.flip(x, dims=(-1,))); lf = lf["ink"] if isinstance(lf, dict) else lf
                    prob = torch.sigmoid(0.5 * (lo[0, 0] + torch.flip(lf[0, 0], dims=(-1,))).float())
                    out[k, y0:y1, x0:x1] += (prob * window)[inner]
                    weight[k, y0:y1, x0:x1] += window[inner]
                    ic.breathe()
        return out / weight.clamp(min=1e-9)

    ic.read_ink = read_ink_argus

if __name__ == "__main__":
    print(f"M7_MODE={MODE} TTA={TTA} ZOOM={ZOOM}", flush=True)
    ic.main()
