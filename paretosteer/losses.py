from statistics import median
import torch
from torch.nn import functional as F
from .metrics import safety_penalty_v21, ssim_batch
from .pixels import rgb_to_luma

LIGHT_OBJECTIVES = ("liqe", "clean", "contrast", "dehaze_vivid", "shadow_lift")


def charbonnier_distance(a, b, eps=1e-3, ssim_weight=0.0):
    a, b = a.float(), b.float()
    d = (((a - b).square() + eps**2).sqrt() - eps).mean((1, 2, 3))
    return d + ssim_weight * (1 - ssim_batch(a, b)) if ssim_weight else d


def _anchor(y, ref, raw, lambda_ref, lambda_safe, eps=1e-3, ssim_weight=0.0, *, halo_weight=2.0, buffers=False):
    safe = safety_penalty_v21(y, ref, y_raw=raw, halo_weight=halo_weight)
    anchor = charbonnier_distance(y, ref, eps, ssim_weight).mean()
    barrier = safe["c_total_v21"].mean()
    out = dict(
        loss=lambda_ref * anchor + lambda_safe * barrier,
        l_ref=anchor,
        d_tr_mean=anchor,
        l_safe=barrier,
        safe_rate=safe["is_safe_v21"].float().mean(),
        c_checker=safe["c_checker"].mean(),
        l_structure=F.relu(1 - safe["s_ms_act"]).mean(),
    )
    if buffers:
        out["l_buf"] = _safety_buffers(safe)
        out["loss"] = out["loss"] + out["l_buf"]
    return out


def _batch(value, y):
    t = torch.as_tensor(value, device=y.device, dtype=torch.float32)
    return t.reshape(-1).expand(y.size(0))


def _weighted(d, q):
    return d.mean() if q is None else (d * _batch(q, d)).mean()


def rwr_loss(y_theta, y_ref, y_win, *, y_raw=None, quality_weight=None, eps=1e-3, ssim_weight=0.0, lambda_ref=0.05, lambda_safe=2.0):
    out = _anchor(y_theta, y_ref, y_raw, lambda_ref, lambda_safe, eps, ssim_weight)
    win = charbonnier_distance(y_theta, y_win, eps, ssim_weight)
    reg = _weighted(win, quality_weight)
    return {**out, "loss": out["loss"] + reg, "l_win": reg, "d_tw_mean": win.mean()}


def margin_ranking_loss(
    y_theta, y_ref, y_win, y_lose, *, y_raw=None, margin=0.01, quality_weight=None,
    lambda_win=0.5, lambda_ref=0.05, lambda_safe=2.0, eps=1e-3, ssim_weight=0.0,
):
    out = _anchor(y_theta, y_ref, y_raw, lambda_ref, lambda_safe, eps, ssim_weight)
    win = charbonnier_distance(y_theta, y_win, eps, ssim_weight)
    lose = charbonnier_distance(y_theta, y_lose, eps, ssim_weight)
    pair_sep = charbonnier_distance(y_win, y_lose, eps, ssim_weight).detach()
    eff_margin = (0.5 * pair_sep).clamp_max(margin)
    pref = _weighted(F.relu(eff_margin + win - lose), quality_weight)
    win_term = _weighted(win, quality_weight)
    return {**out, "loss": out["loss"] + pref + lambda_win * win_term, "l_pref": pref, "l_win": win_term, "d_tw_mean": win.mean(), "d_tl_mean": lose.mean()}


def sc_dpo_loss(
    y_theta, y_ref, y_win, y_lose, *, y_raw=None, beta=50.0, quality_weight=None,
    lambda_win=0.5, lambda_pos=1.0, lambda_ref=0.05, lambda_safe=2.0, eps=1e-3, ssim_weight=0.0,
):
    out = _anchor(y_theta, y_ref, y_raw, lambda_ref, lambda_safe, eps, ssim_weight)
    def dist(a, b):
        return charbonnier_distance(a, b, eps, ssim_weight)
    tw, tl = dist(y_theta, y_win), dist(y_theta, y_lose)
    rw, rl = dist(y_ref, y_win), dist(y_ref, y_lose)
    delta = (tl - tw) - (rl - rw)
    beta_b = _batch(beta, delta)
    logit = beta_b * delta
    improved = (rw > 1e-6).float()
    n_pref = improved.sum().clamp_min(1)
    per_sample = torch.where(rw <= 1e-6, F.relu(rl - tl), F.softplus(-logit) / beta_b)
    pref = _weighted(per_sample, quality_weight)
    win_term = _weighted(improved * tw, quality_weight)
    pos = _weighted(improved * F.relu(tw - rw), quality_weight)
    return {
        **out,
        "loss": out["loss"] + pref + lambda_win * win_term + lambda_pos * pos,
        "l_pref": pref, "l_win": win_term, "l_pos": pos,
        "delta_mean": delta.mean(), "logit_mean": logit.mean(),
        "pref_active_rate": improved.mean(), "hinge_rate": (1 - improved).mean(),
        "pref_delta_mean": (improved * delta).sum() / n_pref,
        "pref_logit_mean": (improved * logit).sum() / n_pref,
        "d_tw_mean": tw.mean(), "d_tl_mean": tl.mean(),
    }


def calibrate_task_betas(pair_distances_by_task, beta_min=10.0, beta_max=200.0):
    return {t: min(beta_max, max(beta_min, 1.0 / max(median(ds), 1e-6))) for t, ds in pair_distances_by_task.items()}


def _local_mean(x, k=5):
    k = max(1, min(k, *x.shape[-2:]))
    if k % 2 == 0:
        k -= 1
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def _safety_buffers(safe):
    return (
        0.5 * F.relu(0.95 - safe["s_ms_act"]).mean()
        + F.relu(0.86 - safe["s_loc_act"]).mean()
        + 2.5 * (F.relu(safe["delta_hi"] - 0.012) + F.relu(safe["delta_lo"] - 0.012)).mean()
        + 1.5 * F.relu(safe["c_graywash"] - 0.015).mean()
        + 1.5 * F.relu(safe["c_bleach"] - 0.004).mean()
    )


def _local_stats(base):
    # Fix the mask to y0 so the model cannot hide added noise by changing the mask.
    mu = _local_mean(base)
    var = (_local_mean(base.square()) - mu.square()).clamp_min(0)
    return mu, var


def _clean_loss(y, ref):
    mu, var = _local_stats(rgb_to_luma(ref.detach()))
    flat = (2.0 - mu) / (1.0 + var / 0.045**2)
    luma = rgb_to_luma(y)
    chroma = y - luma
    cn5 = (flat * (chroma - _local_mean(chroma, 5)).abs()).mean()
    cn9 = (flat * (chroma - _local_mean(chroma, 9)).abs()).mean()
    tv = sum(
        (flat.narrow(dim, 0, y.size(dim) - 1) * luma.diff(dim=dim).abs()).mean()
        for dim in (2, 3) if y.size(dim) > 1
    )
    return 3.0 * (0.55 * cn5 + 0.45 * cn9 + 0.22 * tv)


def _band_loss(luma, target, bands):
    loss = luma.new_zeros(())
    for scale, weight, gain in bands:
        if min(luma.shape[-2:]) >= scale * 2:
            a, b = F.avg_pool2d(luma, scale), F.avg_pool2d(target, scale)
            loss = loss + weight * F.l1_loss(a - _local_mean(a), gain * (b - _local_mean(b)))
    return loss


def _contrast_loss(y, ref):
    # Remove a constant before pooling so flat gray shifts have exactly zero cost even in float32.
    y = y - y[:, :1, :1, :1].detach()
    ref = ref - ref[:, :1, :1, :1].detach()
    luma, base = rgb_to_luma(y), rgb_to_luma(ref)
    contrast = _band_loss(luma, base, ((2, 0.8, 1.40), (4, 1.1, 1.40), (8, 1.1, 1.40)))
    color = F.l1_loss(_local_mean(y - luma), 1.22 * _local_mean(ref - base))
    return 1.5 * contrast + 0.9 * color


def _dehaze_vivid_loss(y, ref):
    ref_d = ref.detach().clamp(0.0, 1.0)
    luma_ref = rgb_to_luma(ref_d)
    q05 = torch.quantile(luma_ref.flatten(1), 0.05, dim=1).view(-1, 1, 1, 1)
    veil = 0.58 * (q05 - 0.05).clamp(0.0, 0.28)
    w_dark_safe = (ref_d / 0.14).clamp(0.0, 1.0)
    y_dehaze = ((ref_d - veil * w_dark_safe) / (1.0 - 0.72 * veil).clamp_min(0.65)).clamp(0.0, 1.0)
    l_dh, luma_y = rgb_to_luma(y_dehaze), rgb_to_luma(y)
    macro_tone = F.l1_loss(_local_mean(y, 9), _local_mean(y_dehaze, 9))
    contrast = _band_loss(luma_y, l_dh, ((2, 0.5, 1.32), (4, 1.0, 1.42), (8, 1.2, 1.48), (16, 1.0, 1.45)))
    color = F.l1_loss(_local_mean(y - luma_y), 1.28 * _local_mean(y_dehaze - l_dh))
    return 1.6 * macro_tone + 1.1 * contrast + 0.9 * color


def _shadow_lift_loss(y, ref, gamma=0.70):
    ref_d = ref.detach().clamp(0.0, 1.0)
    luma0 = rgb_to_luma(ref_d)
    luma_target = luma0.clamp_min(1e-6).pow(gamma)
    s_raw = (luma_target + 0.04) / (luma0 + 0.04)
    s_cap = (0.975 / ref_d.amax(dim=1, keepdim=True).clamp_min(0.05)).clamp_min(1.0)
    y_lift = (ref_d * torch.minimum(s_raw, s_cap)).clamp(0.0, 1.0)
    tone = F.l1_loss(_local_mean(y, 7), _local_mean(y_lift, 7))
    luma_y = rgb_to_luma(y)
    detail = _band_loss(luma_y, rgb_to_luma(y_lift), ((2, 0.7, 1.12), (4, 1.0, 1.12), (8, 1.0, 1.12)))
    chroma_y = y - luma_y
    mu, var = _local_stats(luma0)
    dark_flat = (1.5 - mu).clamp_min(0.2) / (1.0 + var / 0.045**2)
    denoise = (dark_flat * (chroma_y - _local_mean(chroma_y)).abs()).mean()
    return 1.8 * tone + detail + 0.8 * denoise


_PHYSICAL_LOSSES = {
    "clean": (_clean_loss, 2.0),
    "contrast": (_contrast_loss, 4.0),
    "dehaze_vivid": (_dehaze_vivid_loss, 4.0),
    "shadow_lift": (_shadow_lift_loss, 3.0),
}


def lightweight_liqe_loss(
    y_theta, y_ref, liqe_metric, *, y_raw=None, liqe_y0=None, floor_thresh=0.60, floor_temp=0.15, objective="liqe",
    lift_scale=0.5, drop_deadband=0.35, lambda_lift=0.25, lambda_drop=1.0, lambda_ref=0.10, lambda_safe=2.0,
):
    if objective not in LIGHT_OBJECTIVES or floor_temp <= 0:
        raise ValueError("Invalid explorer objective or floor temperature")
    if liqe_metric is None and (lambda_lift or lambda_drop):
        raise ValueError("Nonzero lift/drop weights require a LIQE metric")
    physical, halo_weight = _PHYSICAL_LOSSES.get(objective, (None, 2.0))
    out = _anchor(y_theta, y_ref, y_raw, lambda_ref, lambda_safe, halo_weight=halo_weight, buffers=physical is not None)
    if liqe_metric is None:
        delta = lift = drop = active = y_theta.new_zeros(())
    else:
        with torch.no_grad():
            q0 = _batch(liqe_metric(y_ref) if liqe_y0 is None else liqe_y0, y_ref).detach()
        delta = _batch(liqe_metric(y_theta), y_theta) - q0
        active = torch.sigmoid((q0 - floor_thresh) / floor_temp)
        lift = -(active * torch.tanh(delta / lift_scale)).mean()
        drop = (active * F.relu(-delta - drop_deadband)).mean()
    if physical is not None:
        term = physical(y_theta.float(), y_ref.float())
        out[f"l_{objective}"] = term
        out["loss"] = out["loss"] + term
    return {
        **out,
        "loss": out["loss"] + lambda_lift * lift + lambda_drop * drop,
        "q_delta": delta.mean(), "l_lift": lift, "l_drop": drop, "active_rate": active.mean(),
    }
