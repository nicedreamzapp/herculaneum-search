"""argus-v3 2.5D ink reader: network definition, checkpoint loader and per-window normalization.

Copied from ericnyt/vesuvius-3d-recto-stos src/recto_stos/crop_recto_bridge.py @ c322b77e (MIT, see
_vendor/LICENSES/vesuvius-3d-recto-stos-MIT.txt). Network classes and robust_mad_normalize_slab are unchanged; the
loader keeps the same config parsing but only reads a local file, with weights_only=True (no pickle code runs).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

class _ConvDropoutNormReLU2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        conv_bias: bool = True,
        with_nonlin: bool = True,
    ) -> None:
        super().__init__()
        ops: list[nn.Module] = []
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            bias=conv_bias,
        )
        ops.append(self.conv)
        self.norm = nn.InstanceNorm2d(out_ch, eps=1e-5, affine=True)
        ops.append(self.norm)
        if with_nonlin:
            self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class _StackedConvBlocks2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            _ConvDropoutNormReLU2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, conv_bias=True, with_nonlin=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _BasicBlockD2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _ConvDropoutNormReLU2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, conv_bias=True, with_nonlin=True
        )
        self.conv2 = _ConvDropoutNormReLU2d(
            out_ch, out_ch, kernel_size=kernel_size, stride=1, conv_bias=True, with_nonlin=False
        )
        self.nonlin2 = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
        has_stride = stride != 1
        requires_proj = in_ch != out_ch
        if has_stride or requires_proj:
            skip_ops: list[nn.Module] = []
            if has_stride:
                skip_ops.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            if requires_proj:
                skip_ops.append(
                    _ConvDropoutNormReLU2d(in_ch, out_ch, kernel_size=1, stride=1, conv_bias=False, with_nonlin=False)
                )
            self.skip: nn.Module = nn.Sequential(*skip_ops)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))


class _StackedResidualStage2d(nn.Module):
    def __init__(self, n_blocks: int, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = [_BasicBlockD2d(in_ch, out_ch, kernel_size=3, stride=stride)]
        for _ in range(1, n_blocks):
            blocks.append(_BasicBlockD2d(out_ch, out_ch, kernel_size=3, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _ResidualEncoder2d(nn.Module):
    def __init__(
        self,
        stem_channels: int,
        features_per_stage: Sequence[int],
        n_blocks_per_stage: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        in_ch = 2 * int(stem_channels)
        stem_out = int(features_per_stage[0])
        self.stem = _StackedConvBlocks2d(in_ch, stem_out, kernel_size=3, stride=1)
        cur_ch = stem_out
        stages: list[nn.Module] = []
        for feat, n_blk, st in zip(features_per_stage, n_blocks_per_stage, strides):
            stages.append(_StackedResidualStage2d(int(n_blk), cur_ch, int(feat), int(st)))
            cur_ch = int(feat)
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _SharedDecoder2d(nn.Module):
    def __init__(self, features_per_stage: Sequence[int], strides: Sequence[int]) -> None:
        super().__init__()
        n_stages = len(features_per_stage)
        transp: list[nn.Module] = []
        dec_stages: list[nn.Module] = []
        for s in range(1, n_stages):
            below_ch = int(features_per_stage[-s])
            skip_ch = int(features_per_stage[-(s + 1)])
            st = int(strides[-s])
            transp.append(nn.ConvTranspose2d(below_ch, skip_ch, kernel_size=st, stride=st, bias=True))
            dec_stages.append(_StackedConvBlocks2d(2 * skip_ch, skip_ch, kernel_size=3, stride=1))
        self.stages = nn.ModuleList(dec_stages)
        self.transpconvs = nn.ModuleList(transp)
        self.seg_layers = nn.ModuleList()

    def forward(self, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for s, (up, conv_stage) in enumerate(zip(self.transpconvs, self.stages)):
            x = up(x)
            x = torch.cat((x, skips[-(s + 2)]), dim=1)
            x = conv_stage(x)
        return x


class _MultiTaskBody2d(nn.Module):
    def __init__(
        self,
        stem_channels: int,
        features_per_stage: Sequence[int],
        n_blocks_per_stage: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        self.shared_encoder = _ResidualEncoder2d(stem_channels, features_per_stage, n_blocks_per_stage, strides)
        self.shared_decoder = _SharedDecoder2d(features_per_stage, strides)
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(int(features_per_stage[0]), 1, kernel_size=1, bias=True)})

    def forward(self, x_bcyx: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = self.shared_encoder(x_bcyx)
        feat = self.shared_decoder(skips)
        return {"ink": self.task_heads["ink"](feat)}


class _LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.attention_logits.weight)
        nn.init.zeros_(self.attention_logits.bias)

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        feat = self.features(image_bczyx)
        weights = torch.softmax(self.attention_logits(feat).float(), dim=2)
        attn_pooled = (feat * weights.to(feat.dtype)).sum(dim=2)
        max_pooled = feat.amax(dim=2)
        return torch.cat([attn_pooled, max_pooled], dim=1)


class Local3DStem2DUNet(nn.Module):
    """Standalone 508-key Local3DStem2DUNet compatible with whitelisted Reader-v4 and Reader-v3."""

    def __init__(
        self,
        *,
        input_depth: int = 17,
        stem_channels: int = 16,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: Sequence[int] = (1, 3, 4, 6, 6, 6),
        strides: Sequence[int] = (1, 2, 2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.stem_channels = int(stem_channels)
        self.total_stride = int(np.prod(strides))
        self.network = _MultiTaskBody2d(stem_channels, features_per_stage, n_blocks_per_stage, strides)
        self.depth_fusion = _LocalDepthFusionStem(int(stem_channels))

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        if image_bczyx.ndim != 5 or int(image_bczyx.shape[1]) != 1:
            raise ValueError(f"Expected [B, 1, D, H, W], got {tuple(image_bczyx.shape)}")
        if int(image_bczyx.shape[2]) != self.input_depth:
            raise ValueError(f"Expected input_depth={self.input_depth}, got {int(image_bczyx.shape[2])}")
        return self.network(self.depth_fusion(image_bczyx))["ink"]



def load_whitelisted_25d_reader(path: str | Path, *, device: str | torch.device = "cpu") -> Local3DStem2DUNet:
    """Same parsing as recto-stos load_whitelisted_25d_reader for a local .pth file."""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    state: Mapping[str, Any] | None = None
    if isinstance(payload, Mapping):
        for key in ("ema_model", "model", "state_dict", "model_state_dict"):
            cand = payload.get(key)
            if isinstance(cand, Mapping) and len(cand) > 0:
                state = cand
                break
        if state is None and all(isinstance(v, torch.Tensor) for v in payload.values()):
            state = payload
    if state is None:
        raise ValueError(f"Unsupported 2.5D reader checkpoint structure: {path}")

    def _parse_stride_entry(val: Any) -> int:
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            return int(val[0])
        return int(val)

    cleaned = {(str(k)[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
    cfg = payload.get("config", {}) if isinstance(payload, Mapping) else {}
    mcfg = cfg.get("model_config", cfg.get("model", {})) if isinstance(cfg, Mapping) else {}
    patch_sz = cfg.get("patch_size", mcfg.get("crop_size", [17, 384, 384])) if isinstance(cfg, Mapping) else [17, 384, 384]
    stem_ch = int(mcfg.get("stem_channels", 16)) if isinstance(mcfg, Mapping) else 16
    depth = int(patch_sz[0]) if isinstance(patch_sz, Sequence) and len(patch_sz) == 3 else 17
    feats = tuple(int(v) for v in mcfg.get("features_per_stage", (32, 64, 128, 256, 320, 320)))
    n_blks = tuple(int(v) for v in mcfg.get("n_blocks_per_stage", (1, 3, 4, 6, 6, 6)))
    strides = tuple(_parse_stride_entry(v) for v in mcfg.get("strides", (1, 2, 2, 2, 2, 2)))
    model = Local3DStem2DUNet(input_depth=depth, stem_channels=stem_ch, features_per_stage=feats,
                              n_blocks_per_stage=n_blks, strides=strides)
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval()


def robust_mad_normalize_slab(
    slab_dhw: np.ndarray,
    valid_hw: np.ndarray | None = None,
    *,
    crop_stats: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Apply [p1, p99] clip + 1.4826*MAD normalization per [17, H, W] window matching Reader-v4/v3."""
    patch = np.asarray(slab_dhw, dtype=np.float32)
    if crop_stats is not None:
        p_lo, p_hi, med, scale = crop_stats
        clipped = np.clip(patch, p_lo, p_hi)
        normed = (clipped - med) / max(scale, 1e-6)
        if valid_hw is not None:
            normed = np.where(valid_hw[None, :, :], normed, 0.0)
        return normed.astype(np.float32)

    if valid_hw is not None and np.any(valid_hw):
        vals = patch[:, valid_hw]
    else:
        vals = patch.ravel()
    if vals.size == 0 or not np.any(vals != 0.0):
        return np.zeros_like(patch, dtype=np.float32)
    p_lo_a, p_hi_a = np.percentile(vals, [0.5, 99.9])
    p_lo_f, p_hi_f = float(p_lo_a), float(p_hi_a)
    if p_hi_f <= p_lo_f + 1e-6:
        clipped = patch
    else:
        clipped = np.clip(patch, p_lo_f, p_hi_f)
    c_vals = clipped[:, valid_hw] if (valid_hw is not None and np.any(valid_hw)) else clipped.ravel()
    med = float(np.median(c_vals))
    mad = float(np.median(np.abs(c_vals - med)))
    std = float(np.std(c_vals))
    scale = 1.4826 * mad
    if scale < max(1e-5, 0.1 * std):
        scale = max(std, 1e-4)
    normed = (clipped - med) / scale
    if valid_hw is not None:
        normed = np.where(valid_hw[None, :, :], normed, 0.0)
    return normed.astype(np.float32)

