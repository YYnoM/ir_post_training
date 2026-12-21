"""Safety constraints, directional attribute probes, smooth R_target, and evaluation metrics.

Implements every Codex Round-2 mathematical requirement:
  - Per-RGB-channel added clipping strictly relative to frozen y0 (no dual-ref loophole).
  - Multi-scale SSIM structure-only barrier (exact positive-affine invariance).
  - Smooth C^inf 1-Lipschitz R_target via stable log_cosh with exact peak at Delta == u.
  - Explicit sRGB -> linear RGB -> XYZ D65 -> CIE Lab (a*, b*)/100 conversion.
  - Genuine cross-control monotonicity violation and tie-aware Kendall's tau-b.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from .pixels import _gaussian_blur, rgb_to_ycbcr

AXIS_NAMES: Tuple[str, str, str] = ("clean", "exp", "atm")
DEFAULT_SCALES: Dict[str, float] = {
    "clean": math.log(2.0),  # halving HH_1 MAD grain floor == +1.0
    "exp": 0.10,             # +0.10 Rec.709 luminance shift == +1.0
    "atm": 0.03,             # floor scale in Lab/100 units (3 DeltaE_ab)
}


def srgb_to_lab_ab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB [0, 1] (B, 3, H, W) to normalized CIE Lab (a*, b*) / 100."""
    x = rgb.float().clamp(0.0, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, torch.pow(((x + 0.055) / 1.055).clamp_min(1e-7), 2.4))
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    # sRGB D65 -> XYZ normalized by reference white (0.95047, 1.00000, 1.08883)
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
    return torch.stack([a_star, b_star], dim=1)  # (B, 2, H, W)


def added_clipping_penalty(
    y: torch.Tensor,
    y0: torch.Tensor,
    hi_thresh: float = 0.96,
    lo_thresh: float = 0.04,
    margin: float = 0.005,
) -> Dict[str, torch.Tensor]:
    """Per-RGB-channel added highlight/shadow clipping strictly relative to frozen y0.

    Closes the dual-reference loophole where max(h(x), h(y0)) would allow reintroducing
    clipping already repaired by the frozen backbone, and catches single-channel saturation.
    """
    yc = y.float().clamp(0.0, 1.0)
    y0c = y0.float().clamp(0.0, 1.0)
    h_hi_y = ((yc - hi_thresh) / (1.0 - hi_thresh)).clamp(0.0, 1.0)
    h_hi_0 = ((y0c - hi_thresh) / (1.0 - hi_thresh)).clamp(0.0, 1.0)
    h_lo_y = ((lo_thresh - yc) / lo_thresh).clamp(0.0, 1.0)
    h_lo_0 = ((lo_thresh - y0c) / lo_thresh).clamp(0.0, 1.0)

    # Mean across channels and pixels (B,)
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
    """Multi-scale SSIM structure-only correlation s_MS(y, y0) on Rec.709 luminance.

    Mathematically equal to 1.0 under exact positive-affine local luminance shifts Y' = aY + b.
    """
    l1, _, _ = rgb_to_ycbcr(y.float().clamp(0.0, 1.0))
    l2, _, _ = rgb_to_ycbcr(y0.float().clamp(0.0, 1.0))

    scores = []
    cur1, cur2 = l1, l2
    for scale_idx, w in enumerate(weights):
        if scale_idx > 0:
            if min(cur1.shape[-2], cur1.shape[-1]) < 16:
                break
            cur1 = F.avg_pool2d(cur1, kernel_size=2, stride=2)
            cur2 = F.avg_pool2d(cur2, kernel_size=2, stride=2)
        mu1 = _gaussian_blur(cur1, sigma=1.5, radius=5)
        mu2 = _gaussian_blur(cur2, sigma=1.5, radius=5)
        var1 = (_gaussian_blur(cur1 * cur1, sigma=1.5, radius=5) - mu1 * mu1).clamp_min(0.0)
        var2 = (_gaussian_blur(cur2 * cur2, sigma=1.5, radius=5) - mu2 * mu2).clamp_min(0.0)
        cov12 = _gaussian_blur(cur1 * cur2, sigma=1.5, radius=5) - mu1 * mu2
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
    """Minimal 2-term safety penalty C(y; y0) = C_clip + struct_weight * ReLU(tau_struct - s_MS)."""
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
    """Compute interpretable directional probes (phi_clean, phi_exp, phi_atm) + diagnostics.

    Notes:
      - phi_clean: -log(median(|HH_1(Y)|)/0.6745 + 1e-3). Task-dependent; Gate A audits
        agreement separately per degradation before weighting in training.
      - phi_exp: global mean Rec.709 luminance Y; dark-zone luminance y_dark logged separately.
      - phi_atm: clamped projection of mean normalized Lab (a*, b*)/100 along input cast direction
        d_x = mu_ab(x) / max(||mu_ab(x)||, 1e-6). Zero-guarded when input has zero cast.
    """
    yc = y.float().clamp(0.0, 1.0)
    xc = x.float().clamp(0.0, 1.0)

    Y_y, _, _ = rgb_to_ycbcr(yc)
    Y_x, _, _ = rgb_to_ycbcr(xc)

    # 1. Haar diagonal subband HH_1 MAD noise-floor proxy
    H_even = (Y_y.shape[-2] // 2) * 2
    W_even = (Y_y.shape[-1] // 2) * 2
    Y_e = Y_y[:, 0, :H_even, :W_even]
    hh1 = 0.5 * (Y_e[:, 0::2, 0::2] - Y_e[:, 0::2, 1::2] - Y_e[:, 1::2, 0::2] + Y_e[:, 1::2, 1::2])
    if not H_even or not W_even:
        sigma_hf = torch.zeros(y.shape[0], device=y.device, dtype=torch.float32)
    else:
        sigma_hf = hh1.abs().flatten(1).median(dim=1).values / 0.6745
    phi_clean = -torch.log(sigma_hf + 1e-3)

    # 2. Global luminance + input-fixed bottom-25% dark-zone luminance diagnostic
    phi_exp = Y_y.mean(dim=(1, 2, 3))
    B = Y_x.shape[0]
    y_x_flat = Y_x.reshape(B, -1)
    y_y_flat = Y_y.reshape(B, -1)
    q25 = torch.quantile(y_x_flat, 0.25, dim=1, keepdim=True)
    dark_mask = (y_x_flat <= q25).float()
    y_dark = (y_y_flat * dark_mask).sum(dim=1) / dark_mask.sum(dim=1).clamp_min(1.0)

    # 3. Clamped normalized Lab cast projection
    mu_ab_x = srgb_to_lab_ab(xc).mean(dim=(2, 3))  # (B, 2)
    mu_ab_y = srgb_to_lab_ab(yc).mean(dim=(2, 3))  # (B, 2)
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
    """Standardized signed attribute shifts Delta_d = (phi_d(y) - phi_d(y0)) / s_d."""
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
    """Numerically stable log(cosh(t)) = |t| + log1p(exp(-2|t|)) - log(2)."""
    at = t.abs()
    return at + torch.log1p(torch.exp(-2.0 * at)) - math.log(2.0)


def r_act_smooth(delta: torch.Tensor, u_d: torch.Tensor, b: float = 0.35) -> torch.Tensor:
    """Smooth C^inf 1-Lipschitz target alignment reward (unique global max at delta == u_d).

    Properties:
      - r_act_smooth(0, u_d) == 0
      - d/d(delta) r_act_smooth == -tanh((delta - u_d) / b) in [-1, +1]
      - argmax_delta r_act_smooth == u_d for EVERY u_d in [-1, +1] (no overshoot bug!)
    """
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
    """Smooth target-alignment reward R_target(y; x, y0, u). Safely returns 0 at u == 0."""
    B = y.shape[0]
    if u.ndim == 1:
        u = u.unsqueeze(0).expand(B, -1)
    u_f = u.float()

    d = normalized_deltas(y, x, y0) if precomputed is None else precomputed
    deltas = torch.stack([d["clean"], d["exp"], d["atm"]], dim=-1)  # (B, 3)
    w_dyn = torch.stack(
        [
            torch.full((B,), axis_weights[0], device=y.device, dtype=torch.float32),
            torch.full((B,), axis_weights[1], device=y.device, dtype=torch.float32),
            axis_weights[2] * d["w_atm"],
        ],
        dim=-1,
    )

    active = u_f.abs() > 1e-6  # (B, 3)
    n_act = active.float().sum(dim=-1)  # (B,)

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
    """Per-image PSNR capped at 100 dB."""
    mse = (y.float().clamp(0.0, 1.0) - ref.float().clamp(0.0, 1.0)).square().mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def ssim_batch(y: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    y1 = y.float().clamp(0.0, 1.0)
    y2 = ref.float().clamp(0.0, 1.0)
    c1, c2 = 0.01**2, 0.03**2
    mu1 = _gaussian_blur(y1, sigma=1.5, radius=5)
    mu2 = _gaussian_blur(y2, sigma=1.5, radius=5)
    v1 = (_gaussian_blur(y1 * y1, sigma=1.5, radius=5) - mu1 * mu1).clamp_min(0.0)
    v2 = (_gaussian_blur(y2 * y2, sigma=1.5, radius=5) - mu2 * mu2).clamp_min(0.0)
    cov = _gaussian_blur(y1 * y2, sigma=1.5, radius=5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2)
    score = num / den
    if min(score.shape[-2:]) > 10:
        score = score[:, :, 5:-5, 5:-5]
    return score.mean(dim=(1, 2, 3))


def kendall_tau_b(x_vals: Sequence[float], y_vals: Sequence[float], tie_eps: float = 1e-4) -> Dict[str, object]:
    """Compute tie-aware Kendall's tau-b plus explicit undefined/constant flag and reversal rate."""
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

    # Adjacent monotonicity violations for sorted x_vals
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


def added_clipping_penalty_v2(
    y, y0, hi_thresh=0.985, lo_thresh=0.015, margin=0.02, y_raw=None
):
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
    return dict(
        c_clip=clip, c_oob=oob, delta_hi=h, delta_lo=low, delta_hi_ch=hi, delta_lo_ch=lo
    )


def _luma_v2(y):
    r, g, b = y.float().clamp(0, 1).split(1, 1)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _moments_v2(x):
    mu = _gaussian_blur(x, 1.5, 5)
    return mu, (_gaussian_blur(x.square(), 1.5, 5) - mu.square()).clamp_min(0)


def _structure_maps(a, b, c3):
    ma, va = _moments_v2(a)
    mb, vb = _moments_v2(b)
    cov = _gaussian_blur(a * b, 1.5, 5) - ma * mb
    return (cov + c3) / torch.sqrt((va + c3) * (vb + c3)), va + vb


def _local_softmin_from_maps(s, w, window=32, stride=16, tau_softmin=0.03, eps=1e-6):
    h, b = w.shape[-2:]
    wh, ww = min(window, h), min(window, b)
    sh, sw = max(1, min(stride, wh)), max(1, min(stride, ww))

    # Pool complete windows, then append the last aligned row and column.
    def pool(t):
        out = F.avg_pool2d(t, (wh, ww), (sh, sw), divisor_override=1)
        if (b - ww) % sw:
            out = torch.cat(
                [
                    out,
                    F.avg_pool2d(
                        t[:, :, :, -ww:], (wh, ww), (sh, sw), divisor_override=1
                    ),
                ],
                3,
            )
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
    std_y = (_moments_v2(a)[1] + 1e-12).sqrt()
    ref = (_moments_v2(b)[1] + 1e-12).sqrt().detach()
    ex = F.relu((std_y + eps_std) / (ref + eps_std) - ratio_thresh)
    w = 0.2 + 0.8 * (ref / (ref.mean((2, 3), keepdim=True) + 1e-6)).clamp(0, 2)
    excess = (w * ex).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1e-6)
    return dict(c_halo=F.relu(excess - margin), halo_excess=excess)


def ssim_structure_ms_v2(y, y0, weights=(0.5, 0.3, 0.2), c3=1e-4, eps=1e-6):
    if not weights or any(w < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    a, b = map(_luma_v2, (y, y0))
    total = 0.0
    w_sum = 0.0
    for i, weight in enumerate(weights):
        if i:
            if min(a.shape[-2:]) < 16:
                break
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        s, w = _structure_maps(a, b, c3)
        total = total + weight * ((s * w).sum((1, 2, 3)) + eps) / (w.sum((1, 2, 3)) + eps)
        w_sum += weight
    if w_sum <= 0.0:
        raise ValueError("Active multi-scale weight sum must be positive")
    return total / w_sum


def local_structure_softmin_v2(
    y, y0, window=32, stride=16, tau_softmin=0.03, c3=1e-4, eps=1e-6
):
    s, w = _structure_maps(_luma_v2(y), _luma_v2(y0), c3)
    return _local_softmin_from_maps(
        s, w, window=window, stride=stride, tau_softmin=tau_softmin, eps=eps
    )


def halo_overshoot_penalty_v2(y, y0, ratio_thresh=1.75, margin=0.03, eps_std=0.02):
    a, b = map(_luma_v2, (y, y0))
    return _halo_from_luma(
        a, b, ratio_thresh=ratio_thresh, margin=margin, eps_std=eps_std
    )


def safety_penalty_v2(
    y,
    y0,
    *,
    y_raw=None,
    tau_clip=0.02,
    tau_struct=0.90,
    tau_loc=0.78,
    tau_halo=0.02,
    struct_weight=5.0,
    loc_weight=3.0,
    halo_weight=2.0,
    weights=(0.5, 0.3, 0.2),
    c3=1e-4,
    eps=1e-6,
):
    if not weights or any(w < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    d = added_clipping_penalty_v2(y, y0, y_raw=y_raw)
    l1, l2 = _luma_v2(y), _luma_v2(y0)
    # Single pass across scales: reuse scale-0 maps for local softmin and scale-1 luma for halo.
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
        ma, va = _moments_v2(a)
        mb, vb = _moments_v2(b)
        cov = _gaussian_blur(a * b, 1.5, 5) - ma * mb
        s = (cov + c3) / torch.sqrt((va + c3) * (vb + c3))
        w = va + vb
        total = total + weight * ((s * w).sum((1, 2, 3)) + eps) / (w.sum((1, 2, 3)) + eps)
        w_sum += weight
        if i == 0:
            loc = _local_softmin_from_maps(s, w, eps=eps)
            if min(a.shape[-2:]) < 16:
                std_y = (va + 1e-12).sqrt()
                ref = (vb + 1e-12).sqrt().detach()
                ex = F.relu((std_y + 0.02) / (ref + 0.02) - 1.75)
                hw = 0.2 + 0.8 * (ref / (ref.mean((2, 3), keepdim=True) + 1e-6)).clamp(0, 2)
                excess = (hw * ex).sum((1, 2, 3)) / hw.sum((1, 2, 3)).clamp_min(1e-6)
                halo = dict(c_halo=F.relu(excess - 0.03), halo_excess=excess)
        elif i == 1:
            std_y = (va + 1e-12).sqrt()
            ref = (vb + 1e-12).sqrt().detach()
            ex = F.relu((std_y + 0.02) / (ref + 0.02) - 1.75)
            hw = 0.2 + 0.8 * (ref / (ref.mean((2, 3), keepdim=True) + 1e-6)).clamp(0, 2)
            excess = (hw * ex).sum((1, 2, 3)) / hw.sum((1, 2, 3)).clamp_min(1e-6)
            halo = dict(c_halo=F.relu(excess - 0.03), halo_excess=excess)
    if w_sum <= 0.0:
        raise ValueError("Active multi-scale weight sum must be positive")
    if halo is None:
        halo = _halo_from_luma(l1, l2)
    assert loc is not None
    ms = total / w_sum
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
        fail_struct=ms < tau_struct,
        fail_loc=ls < tau_loc,
        fail_halo=d["c_halo"] > tau_halo,
        is_safe=(d["c_clip"] <= tau_clip)
        & (ms >= tau_struct)
        & (ls >= tau_loc)
        & (d["c_halo"] <= tau_halo),
    )
    return d

def checkerboard_penalty_v21(
    y, y0, window=32, stride=16, tau_p2=0.003, tau_p4=0.0045, top_frac=0.05, eps=1e-6
):
    r = y.float().clamp(0, 1) - y0.float().clamp(0, 1)
    n, c, h, w = r.shape
    result = {}
    for p, tau in ((2, tau_p2), (4, tau_p4), (8, None)):
        rows, cols = h // p, w // p
        if not rows or not cols:
            energy = r.sum((1, 2, 3))[:, None] * 0
        else:
            phases = F.pixel_unshuffle(r[:, :, : rows * p, : cols * p], p)
            # Append a final flush window on either axis when stride misses the border.
            for axis, size in ((2, rows), (3, cols)):
                width = max(1, min(window // p, size))
                step = max(1, min(stride // p, width))
                pooled = phases.unfold(axis, width, step).mean(-1)
                if (size - width) % step:
                    edge = phases.narrow(axis, size - width, width).mean(
                        axis, keepdim=True
                    )
                    pooled = torch.cat((pooled, edge), axis)
                phases = pooled
            m = phases.reshape(n, c, p, p, -1)
            d = torch.arange(p, device=r.device, dtype=r.dtype) - (p - 1) / 2
            residual = m - m.mean((2, 3), keepdim=True)
            for coord in (d[:, None, None], d[None, :, None]):
                residual = residual - coord * (m * coord).sum((2, 3), keepdim=True) / (
                    p * d.square().sum()
                )
            energy = (
                ((residual.square().mean((2, 3)) + eps * eps).sqrt() - eps)
                .max(1)
                .values
            )
        k = max(1, math.ceil(top_frac * energy.size(1)))
        top = energy.topk(k, dim=1).values
        result[f"e_p{p}"] = top.mean(1)
        if tau is not None:
            result[f"excess_p{p}"] = F.relu(top - tau).mean(1)
    result["c_checker"] = torch.maximum(result["excess_p2"], result["excess_p4"])
    return result


def safety_penalty_v21(
    y,
    y0,
    *,
    y_raw=None,
    tau_clip=0.02,
    tau_struct=0.90,
    tau_loc=0.78,
    tau_halo=0.02,
    tau_checker=0.003,
    checker_weight=20.0,
    **v2_kwargs,
):
    result = safety_penalty_v2(
        y,
        y0,
        y_raw=y_raw,
        tau_clip=tau_clip,
        tau_struct=tau_struct,
        tau_loc=tau_loc,
        tau_halo=tau_halo,
        **v2_kwargs,
    )
    result.update(checkerboard_penalty_v21(y, y0))
    result["fail_checker"] = result["c_checker"] > tau_checker
    result["c_total_v21"] = result["c_total"] + checker_weight * result["c_checker"]
    result["is_safe_v21"] = result["is_safe"] & ~result["fail_checker"]
    return result
