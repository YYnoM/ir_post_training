from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .pixels import _gaussian_blur, rgb_to_luma


def psnr_batch(y: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    mse = (y.float().clamp(0.0, 1.0) - ref.float().clamp(0.0, 1.0)).square().mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def exact_psnr_strength_cap(y0, y_cand, gt, delta_db):
    """Largest per-image strength within delta_db of the baseline RGB PSNR."""
    if not math.isfinite(delta_db) or delta_db < 0:
        raise ValueError("Expected a finite nonnegative PSNR budget")
    dtype = torch.promote_types(y0.dtype, torch.float32)
    y0, y_cand, gt = (t.to(dtype).clamp(0, 1) for t in (y0, y_cand, gt))
    e, r = y0 - gt, y_cand - y0
    dims = (1, 2, 3)
    a, b, c = r.square().mean(dims), (e * r).mean(dims), e.square().mean(dims)
    k = math.expm1(delta_db * math.log(10) / 10)
    root = (b.square() + a * k * c).clamp_min(0).sqrt()
    cap = ((root - b) / a.clamp_min(1e-12)).clamp(0, 1)
    return torch.where(a <= 1e-12, 1.0, torch.where(c <= 1e-12, 0.0, cap))


def ssim_batch(y: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    y1 = y.float().clamp(0.0, 1.0)
    y2 = ref.float().clamp(0.0, 1.0)
    c1, c2 = 0.01**2, 0.03**2
    mu1, v1 = _moments_v2(y1)
    mu2, v2 = _moments_v2(y2)
    cov = _gaussian_blur(y1 * y2, sigma=1.5, radius=5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2)
    score = num / den
    if min(score.shape[-2:]) > 10:
        score = score[:, :, 5:-5, 5:-5]
    return score.mean(dim=(1, 2, 3))


def added_clipping_penalty_v2(y, y0, hi_thresh=0.985, lo_thresh=0.015, margin=0.02, y_raw=None):
    a, b = [t.float().clamp(0, 1) for t in (y, y0)]

    def delta(x, z):
        return F.relu(x.clamp(0, 1) - z.clamp(0, 1)).mean((2, 3))

    hi = delta((a - hi_thresh) / (1 - hi_thresh), (b - hi_thresh) / (1 - hi_thresh))
    lo = delta((lo_thresh - a) / lo_thresh, (lo_thresh - b) / lo_thresh)
    h, low = hi.max(1).values, lo.max(1).values
    clip = F.relu(h - margin) + F.relu(low - margin)
    oob = torch.zeros_like(clip)
    if y_raw is not None:
        raw = y_raw.float()
        oob = (F.relu(raw - 1) + F.relu(-raw)).mean((1, 2, 3))
    return dict(c_clip=clip, c_oob=oob, delta_hi=h, delta_lo=low, delta_hi_ch=hi, delta_lo_ch=lo)


def _luma_v2(y):
    return rgb_to_luma(y.float().clamp(0, 1))


def _moments_v2(x):
    mu = _gaussian_blur(x, 1.5, 5)
    return mu, (_gaussian_blur(x.square(), 1.5, 5) - mu.square()).clamp_min(0)


def _structure_variances(a, b, c3):
    ma, va = _moments_v2(a)
    mb, vb = _moments_v2(b)
    cov = _gaussian_blur(a * b, 1.5, 5) - ma * mb
    return (cov + c3) / torch.sqrt((va + c3) * (vb + c3)), va, vb


def _local_softmin_from_maps(s, w, window=32, stride=16, tau_softmin=0.03, eps=1e-6):
    h, b = w.shape[-2:]
    wh, ww = min(window, h), min(window, b)
    sh, sw = max(1, min(stride, wh)), max(1, min(stride, ww))

    def pool(t):
        out = F.avg_pool2d(t, (wh, ww), (sh, sw), divisor_override=1)
        if (b - ww) % sw:
            out = torch.cat([out, F.avg_pool2d(t[:, :, :, -ww:], (wh, ww), (sh, sw), divisor_override=1)], 3)
        return out

    stacked = torch.cat([s * w, w], 1)
    sums = pool(stacked)
    if (h - wh) % sh:
        sums = torch.cat([sums, pool(stacked[:, :, -wh:])], 2)
    scores = ((sums[:, 0] + eps) / (sums[:, 1] + eps)).flatten(1)
    n = scores.size(1)
    return dict(
        s_loc_act=-tau_softmin
        * (torch.logsumexp(-scores / tau_softmin, 1) - math.log(n)),
        s_loc_min=scores.min(1).values,
        n_windows=n,
    )


def _halo_from_luma(a, b, ratio_thresh=1.75, margin=0.03, eps_std=0.02):
    if min(a.shape[-2:]) >= 16:
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return _halo_from_variances(_moments_v2(a)[1], _moments_v2(b)[1], ratio_thresh, margin, eps_std)


def _halo_from_variances(va, vb, ratio_thresh=1.75, margin=0.03, eps_std=0.02):
    std_y = (va + 1e-12).sqrt()
    ref = (vb + 1e-12).sqrt().detach()
    ex = F.relu((std_y + eps_std) / (ref + eps_std) - ratio_thresh)
    w = 0.2 + 0.8 * (ref / (ref.mean((2, 3), keepdim=True) + 1e-6)).clamp(0, 2)
    excess = (w * ex).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1e-6)
    return dict(c_halo=F.relu(excess - margin), halo_excess=excess)


def ssim_structure_ms_v2(y, y0, weights=(0.5, 0.3, 0.2), c3=1e-4, eps=1e-6):
    return _multiscale(y, y0, weights, c3, eps, safety=False)[0]


def local_structure_softmin_v2(y, y0, window=32, stride=16, tau_softmin=0.03, c3=1e-4, eps=1e-6):
    s, va, vb = _structure_variances(_luma_v2(y), _luma_v2(y0), c3)
    return _local_softmin_from_maps(s, va + vb, window=window, stride=stride, tau_softmin=tau_softmin, eps=eps)


def halo_overshoot_penalty_v2(y, y0, ratio_thresh=1.75, margin=0.03, eps_std=0.02):
    a, b = map(_luma_v2, (y, y0))
    return _halo_from_luma(a, b, ratio_thresh=ratio_thresh, margin=margin, eps_std=eps_std)


def _multiscale(y, y0, weights, c3, eps, *, safety):
    if not weights or any(w < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    l1, l2 = _luma_v2(y), _luma_v2(y0)
    a, b = l1, l2
    total = 0.0
    w_sum = 0.0
    loc = None
    halo = None
    for i, weight in enumerate(weights):
        if i:
            if min(a.shape[-2:]) < 16:
                break
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        s, va, vb = _structure_variances(a, b, c3)
        w = va + vb
        total = total + weight * ((s * w).sum((1, 2, 3)) + eps) / (w.sum((1, 2, 3)) + eps)
        w_sum += weight
        if safety and i == 0:
            loc = _local_softmin_from_maps(s, w, eps=eps)
        if safety and (i == 1 or (i == 0 and min(a.shape[-2:]) < 16)):
            halo = _halo_from_variances(va, vb)
    if w_sum <= 0.0:
        raise ValueError("Active multi-scale weight sum must be positive")
    if safety and halo is None:
        halo = _halo_from_luma(l1, l2)
    return total / w_sum, loc, halo


def safety_penalty_v2(
    y, y0, *, y_raw=None, tau_clip=0.02, tau_struct=0.90, tau_loc=0.78, tau_halo=0.02,
    struct_weight=5.0, loc_weight=3.0, halo_weight=2.0, weights=(0.5, 0.3, 0.2), c3=1e-4, eps=1e-6,
    lo_thresh=0.015, tau_oob=0.01,
):
    ms, loc, halo = _multiscale(y, y0, weights, c3, eps, safety=True)
    d = added_clipping_penalty_v2(y, y0, lo_thresh=lo_thresh, y_raw=y_raw)
    ls = loc["s_loc_act"]
    d.update(halo)
    d.update(
        s_ms_act=ms,
        s_loc_act=ls,
        s_loc_min=loc["s_loc_min"],
        c_struct=F.relu(tau_struct - ms),
        c_loc=F.relu(tau_loc - ls),
    )
    d.update(
        c_total=d["c_clip"]
        + d["c_oob"]
        + struct_weight * d["c_struct"]
        + loc_weight * d["c_loc"]
        + halo_weight * d["c_halo"],
        fail_clip=d["c_clip"] > tau_clip,
        fail_oob=d["c_oob"] > tau_oob,
        fail_struct=ms < tau_struct,
        fail_loc=ls < tau_loc,
        fail_halo=d["c_halo"] > tau_halo,
        is_safe=(d["c_clip"] <= tau_clip)
        & (d["c_oob"] <= tau_oob)
        & (ms >= tau_struct)
        & (ls >= tau_loc)
        & (d["c_halo"] <= tau_halo),
    )
    return d

def checkerboard_penalty_v21(y, y0, window=32, stride=16, tau_p2=0.003, tau_p4=0.0045, top_frac=0.05, eps=1e-6):
    r = y.float().clamp(0, 1) - y0.float().clamp(0, 1)
    n, c, h, w = r.shape
    result = {}
    for p, tau in ((2, tau_p2), (4, tau_p4), (8, None)):
        rows, cols = h // p, w // p
        if not rows or not cols:
            energy = r.sum((1, 2, 3))[:, None] * 0
        else:
            phases = F.pixel_unshuffle(r[:, :, : rows * p, : cols * p], p)
            for axis, size in ((2, rows), (3, cols)):
                width = max(1, min(window // p, size))
                step = max(1, min(stride // p, width))
                pooled = phases.unfold(axis, width, step).mean(-1)
                if (size - width) % step:
                    edge = phases.narrow(axis, size - width, width).mean(axis, keepdim=True)
                    pooled = torch.cat((pooled, edge), axis)
                phases = pooled
            m = phases.reshape(n, c, p, p, -1)
            d = torch.arange(p, device=r.device, dtype=r.dtype) - (p - 1) / 2
            residual = m - m.mean((2, 3), keepdim=True)
            for coord in (d[:, None, None], d[None, :, None]):
                residual = residual - coord * (m * coord).sum((2, 3), keepdim=True) / (p * d.square().sum())
            energy = ((residual.square().mean((2, 3)) + eps * eps).sqrt() - eps).max(1).values
        k = max(1, math.ceil(top_frac * energy.size(1)))
        top = energy.topk(k, dim=1).values
        result[f"e_p{p}"] = top.mean(1)
        if tau is not None:
            result[f"excess_p{p}"] = F.relu(top - tau).mean(1)
    result["c_checker"] = torch.maximum(result["excess_p2"], result["excess_p4"])
    return result


def _band_floor(sorted_luma, q_lo, q_hi):
    n = sorted_luma.size(1)
    lo = int(q_lo * n)
    hi = max(lo + 1, int(q_hi * n))
    return sorted_luma[:, lo:hi].mean(1)


def _photometric_penalty(y, y0, tau_bleach=0.010, tau_graywash=0.040):
    rgb, rgb0 = y.float().clamp(0, 1), y0.float().clamp(0, 1)
    # RMS retains the contribution of colorful regions when WB neutralizes a global cast.
    chroma = (rgb.amax(1) - rgb.amin(1)).square().mean((1, 2)).clamp_min(1e-12).sqrt()
    chroma0 = (rgb0.amax(1) - rgb0.amin(1)).square().mean((1, 2)).clamp_min(1e-12).sqrt()
    luma_img = rgb_to_luma(rgb)
    luma0_img = rgb_to_luma(rgb0)
    sl = luma_img.flatten(1).sort(dim=1).values
    sl0 = luma0_img.flatten(1).sort(dim=1).values
    gw_lo = F.relu(_band_floor(sl, 0.04, 0.06) - (_band_floor(sl0, 0.04, 0.06) + 0.18).clamp_min(0.20))
    gw_mid = F.relu(_band_floor(sl, 0.15, 0.20) - (_band_floor(sl0, 0.15, 0.20) + 0.18).clamp_min(0.20))
    # Spatial 16x16 tile check defeats wide/4-sided padding while staying identically 0 on gamma<=0.65 (max lift 0.1566<0.18).
    if luma_img.shape[-2] >= 16 and luma_img.shape[-1] >= 16:
        ty = F.avg_pool2d(luma_img, 16, stride=16).flatten(1)
        t0 = F.avg_pool2d(luma0_img, 16, stride=16).flatten(1)
        tgw = F.relu(ty - (t0 + 0.18).clamp_min(0.20))
        k = max(1, math.ceil(0.05 * tgw.size(1)))
        gw_tile = tgw.topk(k, dim=1).values.mean(1)
    else:
        gw_tile = gw_lo
    # Avoid unstable ratios on nearly neutral scenes. Allow chroma loss from a darker tone curve.
    bleach = (chroma0 >= 0.04) * F.relu(0.45 * chroma0 - chroma)
    # A gamma of 0.65 alone can lift midtones by nearly 0.16 without raising black.
    graywash = torch.maximum(torch.maximum(gw_lo, gw_mid), gw_tile)
    fail_bleach = bleach > tau_bleach
    fail_graywash = graywash > tau_graywash
    return dict(
        c_bleach=bleach, fail_bleach=fail_bleach,
        c_graywash=graywash, fail_graywash=fail_graywash,
        c_photo=bleach + graywash, fail_photo=fail_bleach | fail_graywash,
    )


def safety_penalty_v21(
    y, y0, *, y_raw=None, tau_clip=0.02, tau_struct=0.90, tau_loc=0.78, tau_halo=0.02,
    tau_checker=0.003, checker_weight=20.0, tau_oob=0.01, **v2_kwargs,
):
    # In already dark regions count a loss of >90% of the signal or a fall below
    # one 8-bit level. A fixed 0.015 band counts a smooth shadow gamma as clipping.
    shadow_floor = (0.1 * y0.float()).clamp(1 / 255, 0.015)
    result = safety_penalty_v2(
        y, y0, y_raw=y_raw, tau_clip=tau_clip, tau_struct=tau_struct, tau_oob=tau_oob,
        tau_loc=tau_loc, tau_halo=tau_halo, lo_thresh=shadow_floor, **v2_kwargs,
    )
    result.update(checkerboard_penalty_v21(y, y0))
    result.update(_photometric_penalty(y, y0))
    result["fail_checker"] = result["c_checker"] > tau_checker
    result["c_total_v21"] = result["c_total"] + checker_weight * result["c_checker"] + result["c_photo"]
    result["is_safe_v21"] = result["is_safe"] & ~result["fail_checker"] & ~result["fail_photo"]
    return result
