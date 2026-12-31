from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from .pixels import _gaussian_blur, _hh1_mad, rgb_to_luma

AXIS_NAMES: Tuple[str, str, str] = ("clean", "exp", "atm")
DEFAULT_SCALES: Dict[str, float] = {
    "clean": math.log(2.0),
    "exp": 0.10,
    "atm": 0.03,
}


def srgb_to_lab_ab(rgb: torch.Tensor) -> torch.Tensor:
    x = rgb.float().clamp(0.0, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, torch.pow(((x + 0.055) / 1.055).clamp_min(1e-7), 2.4))
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > eps, torch.pow(t.clamp_min(1e-8), 1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(X), f(Y), f(Z)
    a_star = 500.0 * (fx - fy) / 100.0
    b_star = 200.0 * (fy - fz) / 100.0
    return torch.stack([a_star, b_star], dim=1)


def added_clipping_penalty(
    y: torch.Tensor,
    y0: torch.Tensor,
    hi_thresh: float = 0.96,
    lo_thresh: float = 0.04,
    margin: float = 0.005,
) -> Dict[str, torch.Tensor]:
    yc = y.float().clamp(0.0, 1.0)
    y0c = y0.float().clamp(0.0, 1.0)
    h_hi_y = ((yc - hi_thresh) / (1.0 - hi_thresh)).clamp(0.0, 1.0)
    h_hi_0 = ((y0c - hi_thresh) / (1.0 - hi_thresh)).clamp(0.0, 1.0)
    h_lo_y = ((lo_thresh - yc) / lo_thresh).clamp(0.0, 1.0)
    h_lo_0 = ((lo_thresh - y0c) / lo_thresh).clamp(0.0, 1.0)

    delta_hi = F.relu(h_hi_y - h_hi_0).mean(dim=(1, 2, 3))
    delta_lo = F.relu(h_lo_y - h_lo_0).mean(dim=(1, 2, 3))
    c_clip = F.relu(delta_hi - margin) + F.relu(delta_lo - margin)
    return {"c_clip": c_clip, "delta_hi": delta_hi, "delta_lo": delta_lo}


def ssim_structure_ms(
    y: torch.Tensor,
    y0: torch.Tensor,
    weights: Tuple[float, float, float] = (0.2, 0.4, 0.4),
    c3: float = 4.5e-4,
) -> torch.Tensor:
    l1 = rgb_to_luma(y.float().clamp(0.0, 1.0))
    l2 = rgb_to_luma(y0.float().clamp(0.0, 1.0))

    scores = []
    cur1, cur2 = l1, l2
    for scale_idx, w in enumerate(weights):
        if scale_idx > 0:
            if min(cur1.shape[-2], cur1.shape[-1]) < 16:
                break
            cur1 = F.avg_pool2d(cur1, kernel_size=2, stride=2)
            cur2 = F.avg_pool2d(cur2, kernel_size=2, stride=2)
        mu1, var1 = _moments_v2(cur1)
        mu2, var2 = _moments_v2(cur2)
        cov12 = _gaussian_blur(cur1 * cur2, 1.5, 5) - mu1 * mu2
        prod = var1 * var2
        zero_p = prod <= 1e-16
        std_prod = torch.where(zero_p, torch.zeros_like(prod),
                               torch.sqrt(torch.where(zero_p, torch.ones_like(prod), prod)))
        s_map = (cov12 + c3) / (std_prod + c3)
        scores.append((w, s_map.mean(dim=(1, 2, 3))))

    w_sum = sum(w for w, _ in scores)
    return sum((w / w_sum) * val for w, val in scores)


def safety_penalty(
    y: torch.Tensor,
    y0: torch.Tensor,
    tau_struct: float = 0.90,
    struct_weight: float = 5.0,
) -> Dict[str, torch.Tensor]:
    clip_d = added_clipping_penalty(y, y0)
    s_ms = ssim_structure_ms(y, y0)
    c_struct = F.relu(tau_struct - s_ms)
    total = clip_d["c_clip"] + struct_weight * c_struct
    return {
        "c_total": total,
        "c_clip": clip_d["c_clip"],
        "c_struct": c_struct,
        "s_ms": s_ms,
        "delta_hi": clip_d["delta_hi"],
        "delta_lo": clip_d["delta_lo"],
    }


def directional_stats(y: torch.Tensor, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    yc = y.float().clamp(0.0, 1.0)
    xc = x.float().clamp(0.0, 1.0)

    Y_y = rgb_to_luma(yc)
    Y_x = rgb_to_luma(xc)

    sigma_hf = _hh1_mad(Y_y[:, 0])
    phi_clean = -torch.log(sigma_hf + 1e-3)

    phi_exp = Y_y.mean(dim=(1, 2, 3))
    B = Y_x.shape[0]
    y_x_flat = Y_x.reshape(B, -1)
    y_y_flat = Y_y.reshape(B, -1)
    q25 = torch.quantile(y_x_flat, 0.25, dim=1, keepdim=True)
    dark_mask = (y_x_flat <= q25).float()
    y_dark = (y_y_flat * dark_mask).sum(dim=1) / dark_mask.sum(dim=1).clamp_min(1.0)

    mu_ab_x = srgb_to_lab_ab(xc).mean(dim=(2, 3))
    mu_ab_y = srgb_to_lab_ab(yc).mean(dim=(2, 3))
    m_x = torch.sqrt((mu_ab_x * mu_ab_x).sum(dim=-1) + 1e-12)
    has_cast = m_x > 1e-5
    d_x = torch.where(has_cast.unsqueeze(-1), mu_ab_x / m_x.unsqueeze(-1).clamp_min(1e-6), torch.zeros_like(mu_ab_x))
    proj = (mu_ab_y * d_x).sum(dim=-1)
    phi_atm = torch.where(has_cast, torch.minimum(proj.clamp_min(0.0), 1.2 * m_x), torch.zeros_like(proj))
    w_atm = (m_x / 0.06).clamp(0.0, 1.0)
    s_atm = (0.5 * m_x).clamp_min(DEFAULT_SCALES["atm"])

    return {
        "clean": phi_clean,
        "exp": phi_exp,
        "atm": phi_atm,
        "y_dark": y_dark,
        "cast_mag": m_x,
        "w_atm": w_atm,
        "s_atm": s_atm,
    }


def normalized_deltas(y: torch.Tensor, x: torch.Tensor, y0: torch.Tensor) -> Dict[str, torch.Tensor]:
    st_y = directional_stats(y, x)
    st_0 = directional_stats(y0, x)
    return {
        "clean": (st_y["clean"] - st_0["clean"]) / DEFAULT_SCALES["clean"],
        "exp": (st_y["exp"] - st_0["exp"]) / DEFAULT_SCALES["exp"],
        "atm": (st_y["atm"] - st_0["atm"]) / st_0["s_atm"],
        "w_atm": st_0["w_atm"],
        "y_dark_delta": (st_y["y_dark"] - st_0["y_dark"]) / DEFAULT_SCALES["exp"],
    }


def log_cosh_stable(t: torch.Tensor) -> torch.Tensor:
    at = t.abs()
    return at + torch.log1p(torch.exp(-2.0 * at)) - math.log(2.0)


def r_act_smooth(delta: torch.Tensor, u_d: torch.Tensor, b: float = 0.35) -> torch.Tensor:
    return b * (log_cosh_stable(u_d / b) - log_cosh_stable((delta - u_d) / b))


def r_target_reward(
    y: torch.Tensor,
    x: torch.Tensor,
    y0: torch.Tensor,
    u: torch.Tensor,
    b: float = 0.35,
    inact_weight: float = 0.25,
    inact_margin: float = 0.15,
    axis_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    *, precomputed: Dict[str, torch.Tensor] | None = None,
) -> Dict[str, torch.Tensor]:
    B = y.shape[0]
    if u.ndim == 1:
        u = u.unsqueeze(0).expand(B, -1)
    u_f = u.float()

    d = normalized_deltas(y, x, y0) if precomputed is None else precomputed
    deltas = torch.stack([d["clean"], d["exp"], d["atm"]], dim=-1)
    w_dyn = torch.stack(
        [
            torch.full((B,), axis_weights[0], device=y.device, dtype=torch.float32),
            torch.full((B,), axis_weights[1], device=y.device, dtype=torch.float32),
            axis_weights[2] * d["w_atm"],
        ],
        dim=-1,
    )

    active = u_f.abs() > 1e-6
    n_act = active.float().sum(dim=-1)

    act_vals = w_dyn * r_act_smooth(deltas, u_f, b=b)
    act_sum = (act_vals * active.float()).sum(dim=-1)
    act_term = torch.where(n_act > 0, act_sum / n_act.clamp_min(1.0), torch.zeros_like(act_sum))

    inact_excess = F.relu(deltas.abs() - inact_margin)
    inact_pen = -inact_weight * (0.5 * torch.tanh(inact_excess / 0.5))
    inact_mask = (~active).float() * (n_act > 0).float().unsqueeze(-1)
    inact_term = (w_dyn * inact_pen * inact_mask).sum(dim=-1) / 3.0

    total = torch.where(n_act > 0, act_term + inact_term, torch.zeros_like(act_term))
    return {"r_target": total, "deltas": deltas, "y_dark_delta": d["y_dark_delta"]}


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


def kendall_tau_b(x_vals: Sequence[float], y_vals: Sequence[float], tie_eps: float = 1e-4) -> Dict[str, object]:
    n = len(x_vals)
    if n != len(y_vals) or n < 2:
        raise ValueError("Need matching sequences of length >= 2")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    reversals = 0
    adj_steps = 0

    for i in range(n):
        for j in range(i + 1, n):
            dx = x_vals[j] - x_vals[i]
            dy = y_vals[j] - y_vals[i]
            tx = abs(dx) <= tie_eps
            ty = abs(dy) <= tie_eps
            if tx and ty:
                ties_x += 1
                ties_y += 1
            elif tx:
                ties_x += 1
            elif ty:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1

    order = sorted(range(n), key=lambda k: x_vals[k])
    for a, b in zip(order[:-1], order[1:]):
        if x_vals[b] - x_vals[a] > tie_eps:
            adj_steps += 1
            if y_vals[b] < y_vals[a] - tie_eps:
                reversals += 1

    n0 = n * (n - 1) / 2.0
    denom = math.sqrt(max(0.0, (n0 - ties_x) * (n0 - ties_y)))
    is_undefined = denom <= 1e-12
    tau_raw = None if is_undefined else (concordant - discordant) / denom
    return {
        "tau_b": tau_raw,
        "tau_b_zero_imputed": 0.0 if is_undefined else float(tau_raw),
        "is_undefined_constant": is_undefined,
        "reversal_rate": (reversals / adj_steps) if adj_steps > 0 else 0.0,
        "dynamic_range": float(max(y_vals) - min(y_vals)),
    }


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
