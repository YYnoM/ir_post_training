"""Two-stage risk-aware router: training, FP64 conformal calibration, and 1-2x forward inference."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import load_frozen_instructir
from .data import load_image_tensor
from .gates import _resolve_device, load_text_cache
from .metrics import psnr_batch, safety_penalty_v21
from .route_cache import (
    PHYS_DIM,
    RESP_DIM,
    VIS_DIM,
    base_forward_with_features,
    compute_stage1_phys,
    compute_stage2_response,
    load_route_cache_dir,
    load_route_experts,
    policy_fingerprint,
)
from .route_data import (
    PREF_PROFILES,
    ROUTE_AXES,
    ROUTE_BUDGETS,
    ROUTE_STRENGTHS,
    ROUTE_TASKS,
    file_sha256,
    verify_rows_against_blacklist,
    write_json_atomic,
    load_route_manifest,
)

N_AXES = len(ROUTE_AXES)
N_STRENGTHS = len(ROUTE_STRENGTHS)
N_BUDGETS = len(ROUTE_BUDGETS)
OUT_DIM = N_STRENGTHS * 3 + N_STRENGTHS * N_BUDGETS + N_BUDGETS  # 5+5+5+15+3 = 33


class FeatureScaler:
    """Train-only standardization + visual PCA transform."""

    def __init__(self, state: Dict[str, torch.Tensor]):
        self.s = {k: v.float().cpu() for k, v in state.items()}

    @classmethod
    def fit(cls, phys: torch.Tensor, vis: torch.Tensor, resp: torch.Tensor, pca_dim: int = 32) -> "FeatureScaler":
        if len(phys) < 2 or len(vis) != len(phys) or len(resp) != len(phys) or not 1 <= pca_dim <= VIS_DIM:
            raise ValueError(f"FeatureScaler requires N >= 2 aligned samples and 1 <= pca_dim <= {VIS_DIM}")

        def stats(x):
            sd, mu = torch.std_mean(x, dim=0, correction=0)
            if not (torch.isfinite(sd).all() and torch.isfinite(mu).all()):
                raise ValueError("Non-finite feature statistics")
            return mu, sd.masked_fill(sd < 1e-5, 1.0)

        p_mu, p_sd = stats(phys)
        p_mu[-len(ROUTE_TASKS):] = 0
        p_sd[-len(ROUTE_TASKS):] = 1
        v_mu, v_sd = stats(vis)
        _, singular, vt = torch.linalg.svd((vis - v_mu) / v_sd, full_matrices=False)
        if not (torch.isfinite(singular).all() and torch.isfinite(vt).all()):
            raise ValueError("Non-finite visual SVD")
        k = min(pca_dim, int((singular > 1e-6 * singular[0]).sum()))
        pca = vt.new_zeros((VIS_DIM, pca_dim))
        pca[:, :k] = vt[:k].T
        r_mu, r_sd = stats(resp.reshape(-1, RESP_DIM))
        return cls(dict(p_mu=p_mu, p_sd=p_sd, v_mu=v_mu, v_sd=v_sd, pca=pca, r_mu=r_mu, r_sd=r_sd))

    @property
    def pca_dim(self) -> int:
        return int(self.s["pca"].shape[1])

    def stage1(self, phys: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        dev = phys.device
        p = (phys - self.s["p_mu"].to(dev)) / self.s["p_sd"].to(dev)
        v = ((vis - self.s["v_mu"].to(dev)) / self.s["v_sd"].to(dev)) @ self.s["pca"].to(dev)
        return torch.cat([p, v], dim=-1)

    def resp(self, r: torch.Tensor) -> torch.Tensor:
        dev = r.device
        return (r - self.s["r_mu"].to(dev)) / self.s["r_sd"].to(dev)


class RouteHead(nn.Module):
    """Axis-shared compact MLP predicting multi-metric gains and fidelity risk logits."""

    def __init__(self, in_dim: int, hidden: Tuple[int, int] = (64, 32), dropout: float = 0.1):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim + N_AXES, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Linear(h2, OUT_DIM),
        )

    def forward(self, feat: torch.Tensor, axis_idx: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if axis_idx is None:
            # Broadcast over all N_AXES -> (B, N_AXES, ...)
            eye = torch.eye(N_AXES, device=feat.device, dtype=feat.dtype)
            x = torch.cat([feat.unsqueeze(-2).expand(*feat.shape[:-1], N_AXES, feat.shape[-1]),
                           eye.expand(*feat.shape[:-1], N_AXES, N_AXES)], dim=-1)
        else:
            oh = F.one_hot(axis_idx.long(), N_AXES).to(feat.dtype)
            x = torch.cat([feat, oh], dim=-1)
        raw = self.net(x)
        return unpack_route_outputs(raw)


def unpack_route_outputs(raw: torch.Tensor) -> Dict[str, torch.Tensor]:
    mu_p = raw[..., :N_STRENGTHS]
    log_sig = raw[..., N_STRENGTHS : 2 * N_STRENGTHS].clamp(-3.0, 2.0)
    l_hat = raw[..., 2 * N_STRENGTHS : 3 * N_STRENGTHS]
    r_end = 3 * N_STRENGTHS + N_STRENGTHS * N_BUDGETS
    risk_logits = raw[..., 3 * N_STRENGTHS : r_end].reshape(*raw.shape[:-1], N_STRENGTHS, N_BUDGETS)
    cap_pred = torch.sigmoid(raw[..., r_end : r_end + N_BUDGETS])
    return dict(mu_p=mu_p, log_sig=log_sig, sig_p=log_sig.exp(), l_hat=l_hat, risk_logits=risk_logits, cap_pred=cap_pred)


def route_loss(pred: Dict[str, torch.Tensor], d_psnr: torch.Tensor, d_lpips: torch.Tensor, s_max: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-2.0 * pred["log_sig"])
    nll = (0.5 * (d_psnr - pred["mu_p"]).square() * inv_var + pred["log_sig"]).mean()
    valid_l = torch.isfinite(d_lpips)
    if valid_l.any():
        l_mse = (pred["l_hat"][valid_l] - 100.0 * d_lpips[valid_l]).square().mean()
    else:
        l_mse = d_psnr.new_zeros(())
    budgets = torch.tensor(ROUTE_BUDGETS, device=d_psnr.device, dtype=d_psnr.dtype)
    y_viol = (d_psnr.unsqueeze(-1) < -budgets).float()
    r_bce = F.binary_cross_entropy_with_logits(pred["risk_logits"], y_viol)
    cap_loss = F.huber_loss(pred["cap_pred"], s_max, delta=0.1)
    rl = pred["risk_logits"]
    mono_s = F.relu(rl[..., :-1, :] - rl[..., 1:, :]).mean()
    mono_b = F.relu(rl[..., :, 1:] - rl[..., :, :-1]).mean()
    return nll + 0.5 * l_mse + r_bce + 0.5 * cap_loss + 0.1 * (mono_s + mono_b)


def ensemble_safety_score(risk_logits_members: torch.Tensor) -> torch.Tensor:
    """FP64 exact negative mixed-probability violation logit h = logit(1 - mean_m sigmoid(l_m)).

    Strictly monotonic in ensemble safety probability with zero FP32 saturation at extreme tails.
    """
    l64 = risk_logits_members.to(torch.float64)
    log_safe = torch.logsumexp(-F.softplus(l64), dim=0)
    log_viol = torch.logsumexp(-F.softplus(-l64), dim=0)
    return log_safe - log_viol


def aggregate_member_preds(member_preds: Sequence[Dict[str, torch.Tensor]], has_lpips: bool = True) -> Dict[str, torch.Tensor]:
    mu_m = torch.stack([p["mu_p"].to(torch.float64) for p in member_preds], dim=0)
    var_m = torch.stack([p["sig_p"].to(torch.float64).square() for p in member_preds], dim=0)
    mu = mu_m.mean(0)
    tot_var = var_m.mean(0) + (mu_m - mu.unsqueeze(0)).square().mean(0)
    l_hat = torch.zeros_like(mu)
    if has_lpips:
        l_hat = torch.stack([p["l_hat"].to(torch.float64) for p in member_preds], dim=0).mean(0)
    h_safe = ensemble_safety_score(torch.stack([p["risk_logits"] for p in member_preds], dim=0))
    return dict(mu_p=mu, sig_p=tot_var.clamp_min(1e-12).sqrt(), l_hat=l_hat, h_safe=h_safe)


def compute_utility(agg: Dict[str, torch.Tensor], profile: str, risk_aversion: float = 0.25) -> torch.Tensor:
    _, lam = PREF_PROFILES[profile]
    return agg["mu_p"] + lam * agg["l_hat"] - risk_aversion * agg["sig_p"]


def _budget_indices(profile: str) -> Tuple[int, int]:
    d_small, _ = PREF_PROFILES[profile]
    return ROUTE_BUDGETS.index(d_small), ROUTE_BUDGETS.index(1.0)


def _binom_cdf_le(n: int, k: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    return min(1.0, sum(math.exp(lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq) for j in range(k + 1)))


def conformal_threshold(scores: Sequence[float], alpha: float, mode: str = "balanced", delta_conf: float = 0.05) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    s_sorted = sorted(float(v) for v in scores)
    if mode == "balanced":
        rank = math.ceil((n + 1) * (1.0 - alpha))
    elif mode == "strict":
        lo, hi = 1, n + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if _binom_cdf_le(n, n - mid, alpha) <= delta_conf:
                hi = mid
            else:
                lo = mid + 1
        rank = lo
    else:
        raise ValueError(f"Unknown risk mode '{mode}'")
    return float("inf") if rank > n else s_sorted[max(0, rank - 1)]


def select_stage1_axis(agg_s1: Dict[str, torch.Tensor], profile: str) -> Optional[int]:
    u = compute_utility(agg_s1, profile)  # (N_AXES, N_STRENGTHS)
    if not torch.isfinite(u).all():
        return None
    best_per_axis = u.amax(dim=-1)
    best_ax = int(torch.argmax(best_per_axis).item())
    return best_ax if float(best_per_axis[best_ax].item()) > 0.0 else None


def select_stage2_strength(
    agg_s2: Dict[str, torch.Tensor],
    is_safe: torch.Tensor,
    profile: str,
    q_small: float,
    q_cat: float,
) -> Optional[int]:
    """Select highest-utility strength strictly passing Safety v2.1 and both conformal thresholds."""
    u = compute_utility(agg_s2, profile)  # (N_STRENGTHS,)
    b_s, b_c = _budget_indices(profile)
    hs, hc = agg_s2["h_safe"][:, b_s], agg_s2["h_safe"][:, b_c]
    best_idx: Optional[int] = None
    best_u = -float("inf")
    for idx in range(N_STRENGTHS):
        if not bool(is_safe[idx].item()):
            continue
        ui, hsi, hci = float(u[idx].item()), float(hs[idx].item()), float(hc[idx].item())
        if not (math.isfinite(ui) and math.isfinite(hsi) and math.isfinite(hci)):
            continue
        # Strict inequality rejects ties; strictly greater U breaks utility ties in favor of smaller strength.
        if ui > 0.0 and hsi > q_small and hci > q_cat and ui > best_u:
            best_u = ui
            best_idx = idx
    return best_idx


class RouteEnsemble:
    """Loaded 3-seed two-stage router ensemble for calibration and inference."""

    def __init__(self, scaler: FeatureScaler, s1_heads: List[RouteHead], s2_heads: List[RouteHead], config: dict):
        self.scaler = scaler
        self.s1_heads = s1_heads
        self.s2_heads = s2_heads
        self.config = config
        self.has_lpips = config.get("has_lpips", False)

    def to(self, device: torch.device) -> "RouteEnsemble":
        self.s1_heads = [h.to(device).eval() for h in self.s1_heads]
        self.s2_heads = [h.to(device).eval() for h in self.s2_heads]
        return self

    @torch.inference_mode()
    def predict_stage1(self, phys: torch.Tensor, vis: torch.Tensor) -> Dict[str, torch.Tensor]:
        z1 = self.scaler.stage1(phys, vis)
        return aggregate_member_preds([h(z1) for h in self.s1_heads], self.has_lpips)

    @torch.inference_mode()
    def predict_stage2(self, phys: torch.Tensor, vis: torch.Tensor, resp: torch.Tensor, axis_idx: int) -> Dict[str, torch.Tensor]:
        z1 = self.scaler.stage1(phys, vis)
        zr = self.scaler.resp(resp)
        z2 = torch.cat([z1, zr], dim=-1)
        ax_t = torch.tensor(axis_idx, device=z2.device, dtype=torch.long)
        return aggregate_member_preds([h(z2, ax_t) for h in self.s2_heads], self.has_lpips)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "RouteEnsemble":
        data = torch.load(path, map_location="cpu", weights_only=False)
        cfg = data["config"]
        scaler = FeatureScaler(data["scaler"])
        s1_dim = PHYS_DIM + scaler.pca_dim
        s1 = [RouteHead(s1_dim, tuple(cfg["hidden"]), cfg["dropout"]) for _ in data["s1_states"]]
        s2 = [RouteHead(s1_dim + RESP_DIM, tuple(cfg["hidden"]), cfg["dropout"]) for _ in data["s2_states"]]
        for m, st in zip(s1, data["s1_states"]):
            m.load_state_dict(st)
        for m, st in zip(s2, data["s2_states"]):
            m.load_state_dict(st)
        return cls(scaler, s1, s2, cfg).to(device)


def _train_single_head(
    x_tr: torch.Tensor, y_tr: Tuple[torch.Tensor, ...], x_dv: Optional[torch.Tensor], y_dv: Optional[Tuple[torch.Tensor, ...]],
    in_dim: int, seed: int, epochs: int, batch_size: int, lr: float, weight_decay: float,
    hidden: Tuple[int, int], dropout: float, device: torch.device,
) -> Tuple[dict, float]:
    torch.manual_seed(seed)
    model = RouteHead(in_dim, hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n = x_tr.shape[0]
    best_loss, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, dp, dl, sm = x_tr[idx].to(device), y_tr[0][idx].to(device), y_tr[1][idx].to(device), y_tr[2][idx].to(device)
            ax = y_tr[3][idx].to(device) if len(y_tr) == 4 else None
            opt.zero_grad(set_to_none=True)
            loss = route_loss(model(xb, ax), dp, dl, sm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            xe, ye = (x_dv, y_dv) if x_dv is not None and len(x_dv) > 0 else (x_tr, y_tr)
            ax_e = ye[3].to(device) if len(ye) == 4 else None
            val = float(route_loss(model(xe.to(device), ax_e), ye[0].to(device), ye[1].to(device), ye[2].to(device)).item())
            if math.isfinite(val) and val < best_loss:
                best_loss = val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if not math.isfinite(best_loss):
        raise ValueError("Non-finite best validation loss")
    return best_state, best_loss


def train_router(
    cache_dir: Path,
    out: Path,
    *,
    seeds: str = "2026,2027,2028",
    pca_dim: int = 32,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.1,
    device: str = "cuda",
) -> dict:
    """Train 3-seed Stage-1 and Stage-2 RouteHead ensemble strictly on train/dev cache."""
    if epochs < 1 or not seeds.strip():
        raise ValueError("Training requires epochs >= 1 and nonempty seeds")
    tr = load_route_cache_dir(Path(cache_dir), splits=["train"])
    cfg_cache = tr["config"]
    policy = cfg_cache["policy_fingerprint"]
    has_lpips = policy["lpips_mode"] != "none"
    if has_lpips and not torch.isfinite(tr["d_lpips"]).all():
        raise ValueError("Missing LPIPS supervision")
    dv = load_route_cache_dir(Path(cache_dir), splits=["dev"]) if "dev" in cfg_cache["splits"] else None
    if has_lpips and dv is not None and not torch.isfinite(dv["d_lpips"]).all():
        raise ValueError("Missing dev LPIPS supervision")
    scaler = FeatureScaler.fit(tr["phys"], tr["vis"], tr["resp"], pca_dim=pca_dim)
    z1_tr = scaler.stage1(tr["phys"], tr["vis"])
    z1_dv = scaler.stage1(dv["phys"], dv["vis"]) if dv else None

    def _expand_s2(d: dict, z1: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        n = z1.shape[0]
        zr = scaler.resp(d["resp"])
        z2 = torch.cat([z1.unsqueeze(1).expand(n, N_AXES, -1), zr], dim=-1).reshape(n * N_AXES, -1)
        ax = torch.arange(N_AXES, dtype=torch.long).unsqueeze(0).expand(n, N_AXES).reshape(-1)
        return z2, (d["d_psnr"].reshape(-1, N_STRENGTHS), d["d_lpips"].reshape(-1, N_STRENGTHS), d["s_max"].reshape(-1, N_BUDGETS), ax)

    z2_tr, y2_tr = _expand_s2(tr, z1_tr)
    z2_dv, y2_dv = _expand_s2(dv, z1_dv) if dv else (None, None)
    dev = _resolve_device(device)
    seed_list = [int(s.strip()) for s in seeds.split(",")]
    hidden = (64, 32)
    s1_states, s2_states, s1_losses, s2_losses = [], [], [], []
    y1_tr = (tr["d_psnr"], tr["d_lpips"], tr["s_max"])
    y1_dv = (dv["d_psnr"], dv["d_lpips"], dv["s_max"]) if dv else None
    for sd in seed_list:
        st1, l1 = _train_single_head(
            z1_tr, y1_tr, z1_dv, y1_dv, z1_tr.shape[-1], sd, epochs, batch_size, lr, weight_decay, hidden, dropout, dev
        )
        st2, l2 = _train_single_head(
            z2_tr, y2_tr, z2_dv, y2_dv, z2_tr.shape[-1], sd + 1000, epochs, batch_size * N_AXES,
            lr, weight_decay, hidden, dropout, dev,
        )
        if not (math.isfinite(l1) and math.isfinite(l2)):
            raise ValueError("Non-finite best validation loss")
        s1_states.append(st1)
        s2_states.append(st2)
        s1_losses.append(l1)
        s2_losses.append(l2)

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    td_pixels = sorted({
        m[col] for d in (tr, dv) if d for m in d["meta"] for col in ("input_sha256", "gt_sha256") if m.get(col)
    })
    if not td_pixels:
        raise ValueError("Cache metadata missing required input_sha256/gt_sha256 provenance")
    cfg = dict(axes=list(ROUTE_AXES), strengths=list(ROUTE_STRENGTHS), budgets=list(ROUTE_BUDGETS),
               pca_dim=pca_dim, hidden=list(hidden), dropout=dropout, seeds=seed_list, cache_config=cfg_cache,
               policy_fingerprint=policy, has_lpips=has_lpips, train_dev_pixel_hashes=td_pixels)
    ckpt_path = out / "router_ensemble.pt"
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(dict(config=cfg, scaler=scaler.s, s1_states=s1_states, s2_states=s2_states), tmp)
    tmp.replace(ckpt_path)
    report = dict(checkpoint=str(ckpt_path), n_train=len(tr["meta"]), n_dev=len(dv["meta"]) if dv else 0,
                  s1_val_losses=s1_losses, s2_val_losses=s2_losses, config=cfg)
    if dv:
        ens = RouteEnsemble.load(ckpt_path, torch.device("cpu"))
        agg = ens.predict_stage1(dv["phys"], dv["vis"])
        report["dev_selected_axes"] = {}
        for profile, (_, lam) in PREF_PROFILES.items():
            if lam and not has_lpips:
                continue
            counts = dict.fromkeys(("y0", *ROUTE_AXES), 0)
            for i in range(len(dv["meta"])):
                axis = select_stage1_axis({k: v[i] for k, v in agg.items()}, profile)
                counts["y0" if axis is None else ROUTE_AXES[axis]] += 1
            report["dev_selected_axes"][profile] = counts
    write_json_atomic(out / "train_router_report.json", report)
    return report


def _encode_score(value):
    if math.isnan(value):
        raise ValueError("NaN calibration score")
    return ("+inf" if value > 0 else "-inf") if math.isinf(value) else value


def _decode_score(value):
    if value in ("+inf", "-inf"):
        return float(value)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid calibration score")
    return float(value)


def resolve_thresholds(cal, task, risk_mode, allow_pooled_fallback=False):
    entry = cal["by_task"].get(task)
    if entry is None:
        if not allow_pooled_fallback:
            return math.inf, math.inf
        entry = cal["pooled"]
    th = entry[risk_mode]
    return _decode_score(th["q_small"]), _decode_score(th["q_cat"])


def parse_choices(raw, allowed, name):
    values = [s.strip() for s in raw.split(",")]
    if len(set(values)) != len(values) or not set(values) <= set(allowed):
        raise ValueError(f"Empty, duplicate or unknown {name}: {raw!r}")
    return values


def _check_profiles(profiles, has_lpips):
    if not has_lpips and any(PREF_PROFILES[p][1] > 0 for p in profiles):
        raise ValueError("Only fidelity is supported without LPIPS supervision")


def _verify_policy(router, cache, adapters, max_side):
    expected = router.config.get("policy_fingerprint", {})
    mode = expected.get("lpips_mode")
    if mode not in ("none", "lpips", "pyiqa") or router.config.get("has_lpips") != (mode != "none"):
        raise ValueError("Missing or inconsistent router policy fingerprint")
    if expected != policy_fingerprint(cache, adapters, max_side, mode):
        raise ValueError("Router policy fingerprint mismatch")
    return expected


def _checkpointed(rows, path, binding, resume, compute):
    """Atomically snapshot an ordered JSONL prefix, including live pixel identity."""
    pixels = [(r["id"], r["input_sha256"], r["gt_sha256"]) for r in rows]
    header = dict(binding, pixels_sha256=hashlib.sha256(json.dumps(pixels).encode()).hexdigest())
    lines = [json.dumps(header, allow_nan=False)]
    if resume and path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or json.loads(lines[0]) != header or len(lines) > len(rows) + 1:
            raise ValueError("Resume progress binding mismatch")
    for i, row in enumerate(rows, 1):
        if i < len(lines):
            record = json.loads(lines[i])
            if record["id"] != row["id"]:
                raise ValueError("Resume row order mismatch")
        else:
            record = dict(id=row["id"], result=compute(row))
            lines.append(json.dumps(record, allow_nan=False))
            if i == 1 or i % 32 == 0 or i == len(rows):
                tmp = path.with_suffix(".jsonl.tmp")
                tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
                tmp.replace(path)
        yield row, record["result"]


@torch.inference_mode()
def calibrate_router(
    manifest: Path,
    cache: Path,
    router_ckpt: Path,
    adapters: Sequence[str] | str,
    out: Path,
    *,
    split: str = "cal",
    profiles: Optional[str] = None,
    resume: bool = False,
    alpha_small: float = 0.10,
    alpha_cat: float = 0.01,
    delta_family: float = 0.05,
    max_side: int = 640,
    exclude_sources: Sequence[Path | str] | None = None,
    device: str = "cuda",
) -> dict:
    """Scene-level split conformal calibration on an independent held-out calibration split."""
    if split not in ("", "cal"):
        raise ValueError("Calibration requires the cal split")
    rows = load_route_manifest(Path(manifest), split=split or None)
    if not split and "split" in rows[0]:
        raise ValueError("Standalone calibration requires a manifest without a split column")
    if any(not r["gt_path"] for r in rows):
        raise ValueError("calibrate-router requires paired GT")
    verify_rows_against_blacklist(rows, exclude_sources)
    dev = _resolve_device(device)
    router = RouteEnsemble.load(Path(router_ckpt), dev)
    policy = _verify_policy(router, cache, adapters, max_side)
    raw_td = router.config.get("train_dev_pixel_hashes")
    if not isinstance(raw_td, list) or not raw_td:
        raise ValueError("Router checkpoint missing required train_dev_pixel_hashes provenance")
    td_pixels = set(raw_td)
    for r in rows:
        for col in ("input_sha256", "gt_sha256"):
            if r.get(col) and r[col] in td_pixels:
                raise ValueError(f"Calibration pixel leakage with train/dev for {r['id']} ({col})")
    if profiles is None:
        profiles = ",".join(PREF_PROFILES) if router.has_lpips else "fidelity"
    prof_list = parse_choices(profiles, PREF_PROFILES, "profiles")
    _check_profiles(prof_list, router.has_lpips)
    binding = dict(policy_fingerprint=policy, router_ckpt_sha256=file_sha256(Path(router_ckpt)),
                   manifest_sha256=file_sha256(Path(manifest)), profiles=prof_list, has_lpips=router.has_lpips)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prototypes = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    experts = load_route_experts(base, adapters, dev)

    def score_row(r):
        x = load_image_tensor(Path(r["input_path"]), max_side=max_side, device=dev)
        gt = load_image_tensor(Path(r["gt_path"]), max_side=max_side, device=dev)
        proto = prototypes[r["prompt_key"]].reshape(1, -1).to(dev)
        y0, vis_vec = base_forward_with_features(base, x, proto)
        phys_vec = compute_stage1_phys(x, y0, r["task"]).to(dev)
        vis_d = vis_vec.to(dev)
        agg1 = router.predict_stage1(phys_vec, vis_d)
        p0 = float(psnr_batch(y0, gt).item())

        # Share each selected expert across profiles.
        chosen_axes = {prof: select_stage1_axis(agg1, prof) for prof in prof_list}
        s2_cache: Dict[int, Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]] = {}
        for ax in {a for a in chosen_axes.values() if a is not None}:
            raw = experts[ROUTE_AXES[ax]](x, proto)
            cand = raw.clamp(0.0, 1.0)
            resp = compute_stage2_response(y0, cand, raw).to(dev)
            agg2 = router.predict_stage2(phys_vec, vis_d, resp, ax)
            ys = torch.cat([torch.lerp(y0, cand, s).clamp_(0.0, 1.0) for s in ROUTE_STRENGTHS], dim=0)
            raws = torch.cat([torch.lerp(y0, raw, s) for s in ROUTE_STRENGTHS], dim=0)
            safe_v = safety_penalty_v21(ys, y0.expand(N_STRENGTHS, -1, -1, -1), y_raw=raws)["is_safe_v21"].cpu()
            dp = (psnr_batch(ys, gt.expand(N_STRENGTHS, -1, -1, -1)) - p0).cpu()
            s2_cache[ax] = (agg2, safe_v, dp)

        scores = [-math.inf, -math.inf]
        for prof, ax in chosen_axes.items():
            if ax is None:
                continue
            agg2, safe_v, dp = s2_cache[ax]
            u2 = compute_utility(agg2, prof)
            b_s, b_c = _budget_indices(prof)
            d_small, _ = PREF_PROFILES[prof]
            for s_idx in range(N_STRENGTHS):
                ui = float(u2[s_idx].item())
                hs = float(agg2["h_safe"][s_idx, b_s].item())
                hc = float(agg2["h_safe"][s_idx, b_c].item())
                if not (bool(safe_v[s_idx].item()) and math.isfinite(ui) and ui > 0.0 and math.isfinite(hs) and math.isfinite(hc)):
                    continue
                dp_i = float(dp[s_idx].item())
                if dp_i < -d_small:
                    scores[0] = max(scores[0], hs)
                if dp_i < -1.0:
                    scores[1] = max(scores[1], hc)
        return [_encode_score(v) for v in scores]

    task_clusters = defaultdict(dict)
    pooled_clusters = {}
    for r, scores in _checkpointed(rows, out / "calibration_progress.jsonl", binding, resume, score_row):
        cid = r.get("cluster_id") or r["scene_id"]
        for group in (task_clusters[r["task"]], pooled_clusters):
            best = group.setdefault(cid, [-math.inf, -math.inf])
            for j, score in enumerate(scores):
                best[j] = max(best[j], _decode_score(score))

    n_tasks = max(1, len(task_clusters))
    delta_each = delta_family / (2.0 * n_tasks)

    def _fit_thresholds(cl_map: Dict[str, List[float]], delta_c: float) -> dict:
        z0 = [v[0] for v in cl_map.values()]
        z1 = [v[1] for v in cl_map.values()]
        result = dict(n_clusters=len(cl_map))
        for mode in ("balanced", "strict"):
            qs = conformal_threshold(z0, alpha_small, mode, delta_c)
            qc = conformal_threshold(z1, alpha_cat, mode, delta_c)
            result[mode] = dict(q_small=_encode_score(qs), q_cat=_encode_score(qc),
                                forced_abstain=math.inf in (qs, qc))
        return result

    by_task = {t: _fit_thresholds(m, delta_each) for t, m in sorted(task_clusters.items())}
    cal_pixels = sorted({r[col] for r in rows for col in ("input_sha256", "gt_sha256") if r.get(col)})
    cal = dict(
        **binding, alpha_small=alpha_small, alpha_cat=alpha_cat, delta_family=delta_family, delta_each=delta_each,
        n_rows=len(rows), max_side=max_side, cal_pixel_hashes=cal_pixels,
        pooled=dict(**_fit_thresholds(pooled_clusters, delta_family / 2.0), standalone=True, joint_with_by_task=False),
        by_task=by_task,
        insufficient_support_tasks={
            mode: [t for t in ROUTE_TASKS if t not in by_task or by_task[t][mode]["forced_abstain"]]
            for mode in ("balanced", "strict")
        },
    )
    write_json_atomic(out / "calibration.json", cal)
    return cal


@torch.inference_mode()
def route_image(
    base: torch.nn.Module,
    experts: Dict[str, torch.nn.Module],
    router: RouteEnsemble,
    x: torch.Tensor,
    proto: torch.Tensor,
    task: str,
    calibration: dict,
    *,
    profile: str = "fidelity",
    risk_mode: str = "balanced",
    allow_pooled_fallback: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """Run Paradigm-B 1-2x forward risk-controlled routing on a single image."""
    _check_profiles([profile], router.has_lpips)
    if profile not in calibration.get("profiles", PREF_PROFILES):
        raise ValueError("Profile absent from calibration")
    y0, vis_vec = base_forward_with_features(base, x, proto)
    n_fwd = 1
    phys_vec = compute_stage1_phys(x, y0, task).to(x.device)
    vis_d = vis_vec.to(x.device)
    agg1 = router.predict_stage1(phys_vec, vis_d)
    ax_idx = select_stage1_axis(agg1, profile)
    if ax_idx is None:
        return y0, dict(adapter="y0", strength=0.0, n_fwd=n_fwd, stage1_abstain=True, safe_v21=True)

    ax_name = ROUTE_AXES[ax_idx]
    raw = experts[ax_name](x, proto)
    n_fwd = 2
    cand = raw.clamp(0.0, 1.0)
    resp = compute_stage2_response(y0, cand, raw).to(x.device)
    agg2 = router.predict_stage2(phys_vec, vis_d, resp, ax_idx)
    ys = torch.cat([torch.lerp(y0, cand, s).clamp_(0.0, 1.0) for s in ROUTE_STRENGTHS], dim=0)
    raws = torch.cat([torch.lerp(y0, raw, s) for s in ROUTE_STRENGTHS], dim=0)
    safe_v = safety_penalty_v21(ys, y0.expand(N_STRENGTHS, -1, -1, -1), y_raw=raws)["is_safe_v21"].cpu()

    thresholds = resolve_thresholds(calibration, task, risk_mode, allow_pooled_fallback)
    s_idx = select_stage2_strength(agg2, safe_v, profile, *thresholds)
    if s_idx is None:
        return y0, dict(adapter="y0", strength=0.0, n_fwd=n_fwd, stage1_axis=ax_name, stage2_abstain=True, safe_v21=True)
    return ys[s_idx : s_idx + 1], dict(
        adapter=ax_name, strength=ROUTE_STRENGTHS[s_idx], n_fwd=n_fwd,
        stage1_axis=ax_name, stage2_abstain=False, safe_v21=True,
    )
