from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

_KR = 0.2126
_KG = 0.7152
_KB = 0.0722


def rgb_to_luma(rgb: torch.Tensor) -> torch.Tensor:
    return _KR * rgb[:, 0:1] + _KG * rgb[:, 1:2] + _KB * rgb[:, 2:3]


def _luma_grad(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    gx = F.pad(y.diff(dim=-1), (0, 1, 0, 0), mode="replicate") if y.shape[-1] > 1 else torch.zeros_like(y)
    gy = F.pad(y.diff(dim=-2), (0, 0, 0, 1), mode="replicate") if y.shape[-2] > 1 else torch.zeros_like(y)
    return gx, gy


def _hh1_mad(y: torch.Tensor) -> torch.Tensor:
    h, w = y.shape[-2:]
    if min(h, w) < 2:
        return y.new_zeros(y.size(0))
    y = y[:, : h // 2 * 2, : w // 2 * 2]
    hh = 0.5 * (y[:, ::2, ::2] - y[:, ::2, 1::2] - y[:, 1::2, ::2] + y[:, 1::2, 1::2])
    return hh.abs().flatten(1).median(dim=1).values / 0.6745


def _gaussian_blur(x: torch.Tensor, sigma: float, radius: int) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-0.5 * (coords / sigma).square())
    k1 = k1 / k1.sum()
    c = x.shape[1]
    kh = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=c)
    return F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kv, groups=c)


def compute_input_fixed_roi_bank(
    x: torch.Tensor,
    y0: torch.Tensor,
    roi_size: int = 84,
) -> List[Tuple[int, int, int, int]]:
    _, _, H, W = x.shape
    ch = max(1, min(roi_size, H // 2 if H >= 64 else H))
    cw = max(1, min(roi_size, W // 2 if W >= 64 else W))

    def best_box(score_map: torch.Tensor) -> Tuple[int, int, int, int]:
        if H == ch and W == cw:
            return (0, 0, W, H)
        pooled = F.avg_pool2d(score_map, kernel_size=(ch, cw), stride=1)
        flat_idx = int(pooled.reshape(-1).argmax().item())
        pw = pooled.shape[-1]
        ty = flat_idx // pw
        tx = flat_idx % pw
        return (tx, ty, tx + cw, ty + ch)

    xc = x.float().clamp(0.0, 1.0)
    y0c = y0.float().clamp(0.0, 1.0)

    b_res = best_box((y0c - xc).abs().mean(dim=1, keepdim=True))
    yx = rgb_to_luma(xc)
    b_dark = best_box((1.0 - yx) * (yx > 0.015).float())
    gx, gy = _luma_grad(rgb_to_luma(y0c))
    b_tex = best_box(gx.abs() + gy.abs())
    return [b_res, b_dark, b_tex]
