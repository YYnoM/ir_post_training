"""FP32 restoration objectives with baseline-relative safety."""

from statistics import median
import torch
from torch.nn import functional as F
from .metrics import safety_penalty_v21, ssim_batch


def charbonnier_distance(a, b, eps=1e-3, ssim_weight=0.0):
    a, b = a.float(), b.float()
    d = (((a - b).square() + eps**2).sqrt() - eps).mean((1, 2, 3))
    return d + ssim_weight * (1 - ssim_batch(a, b)) if ssim_weight else d


def _anchor(y, ref, raw, lambda_ref, lambda_safe, eps=1e-3, ssim_weight=0.0):
    safe = safety_penalty_v21(y, ref, y_raw=raw)
    anchor = charbonnier_distance(y, ref, eps, ssim_weight).mean()
    barrier = safe["c_total_v21"].mean()
    return dict(
        loss=lambda_ref * anchor + lambda_safe * barrier,
        l_ref=anchor,
        d_tr_mean=anchor,
        l_safe=barrier,
        safe_rate=safe["is_safe_v21"].float().mean(),
        c_checker=safe["c_checker"].mean(),
    )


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
    # Cap margin at 0.5 * D(win, lose) so tight-separation pairs stay mathematically feasible.
    pair_sep = charbonnier_distance(y_win, y_lose, eps, ssim_weight).detach()
    eff_margin = (0.5 * pair_sep).clamp_max(margin)
    pref = _weighted(F.relu(eff_margin + win - lose), quality_weight)
    return {**out, "loss": out["loss"] + pref + lambda_win * win.mean(), "l_pref": pref, "l_win": win.mean(), "d_tw_mean": win.mean(), "d_tl_mean": lose.mean()}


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
    logit = _batch(beta, delta) * delta
    # When winner == baseline (e.g. safe_vs_unsafe with win=y0), avoid repulsive push at y == y_ref;
    # only penalize drifting closer to the unsafe loser than y_ref.
    per_sample = torch.where(rw <= 1e-6, F.relu(rl - tl), F.softplus(-logit))
    pref = _weighted(per_sample, quality_weight)
    pos = F.relu(tw - rw).mean()
    return {
        **out,
        "loss": out["loss"] + pref + lambda_win * tw.mean() + lambda_pos * pos,
        "l_pref": pref, "l_win": tw.mean(), "l_pos": pos,
        "delta_mean": delta.mean(), "logit_mean": logit.mean(),
        "d_tw_mean": tw.mean(), "d_tl_mean": tl.mean(),
    }


def calibrate_task_betas(pair_distances_by_task, beta_min=10.0, beta_max=200.0):
    return {t: min(beta_max, max(beta_min, 1.0 / max(median(ds), 1e-6))) for t, ds in pair_distances_by_task.items()}


def lightweight_liqe_loss(
    y_theta, y_ref, liqe_metric, *, y_raw=None, liqe_y0=None, floor_thresh=1.10,
    lift_scale=0.5, drop_deadband=0.35, lambda_lift=0.25, lambda_drop=1.0, lambda_ref=0.10, lambda_safe=2.0,
):
    out = _anchor(y_theta, y_ref, y_raw, lambda_ref, lambda_safe)
    with torch.no_grad():
        q0 = _batch(liqe_metric(y_ref) if liqe_y0 is None else liqe_y0, y_ref).detach()
    delta = _batch(liqe_metric(y_theta), y_theta) - q0
    active = (q0 >= floor_thresh).float()
    lift = -(active * torch.tanh(delta / lift_scale)).mean()
    drop = (active * F.relu(-delta - drop_deadband)).mean()
    return {
        **out,
        "loss": out["loss"] + lambda_lift * lift + lambda_drop * drop,
        "q_delta": delta.mean(), "l_lift": lift, "l_drop": drop, "active_rate": active.mean(),
    }
