"""Output-space post-processing baselines for Gate B attribution against Feature-only.

Every operator is strictly defined in Rec.709 RGB / YCbCr on [0, 1] tensors,
uses explicit parameter bounds, replicate boundary handling, and satisfies exact
zero-action identity (returning y0 unchanged when action == 0).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

D_PIXEL_MIN = 3
D_PIXEL_PLUS = 11

# Rec.709 RGB <-> YCbCr conversion constants (digital range [0, 1], Cb/Cr centered at 0)
_KR = 0.2126
_KG = 0.7152
_KB = 0.0722


def rgb_to_ycbcr(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = _KR * r + _KG * g + _KB * b
    cb = (b - y) / (2.0 * (1.0 - _KB))
    cr = (r - y) / (2.0 * (1.0 - _KR))
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    r = y + 2.0 * (1.0 - _KR) * cr
    b = y + 2.0 * (1.0 - _KB) * cb
    g = (y - _KR * r - _KB * b) / _KG
    return torch.cat([r, g, b], dim=1)


def _box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = 2 * radius + 1
    pad = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(pad, kernel_size=k, stride=1)


def guided_filter_gray(guide: torch.Tensor, src: torch.Tensor, radius: int = 16, eps: float = 0.01) -> torch.Tensor:
    """Fast box-filter Guided Filter on single-channel or multi-channel src with 1-ch guide."""
    mean_I = _box_mean(guide, radius)
    mean_p = _box_mean(src, radius)
    corr_I = _box_mean(guide * guide, radius)
    corr_Ip = _box_mean(guide * src, radius)
    var_I = (corr_I - mean_I * mean_I).clamp_min(0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = _box_mean(a, radius)
    mean_b = _box_mean(b, radius)
    return mean_a * guide + mean_b


def _gaussian_blur(x: torch.Tensor, sigma: float, radius: int) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-0.5 * (coords / sigma).square())
    k1 = k1 / k1.sum()
    C = x.shape[1]
    kh = k1.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=C)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kv, groups=C)
    return out


def _gamma(y: torch.Tensor, gamma: float | torch.Tensor) -> torch.Tensor:
    pos = y > 0
    safe = torch.where(pos, y, torch.ones_like(y))
    return torch.where(pos, safe.pow(gamma), torch.zeros_like(y))


def apply_pixel_only_3(
    y0: torch.Tensor,
    action: torch.Tensor,
    c_exp: float = 0.65,
    c_sat: float = 0.45,
    c_det: float = 0.60,
    *,
    clamp: bool = True,
) -> torch.Tensor:
    """3-dim minimal pixel finish (strictly identity at action == 0).

    Order:
      1. YCbCr conversion of clamped y0
      2. Luma gamma lift: Y -> Y^(2^(-c_exp * a0))
      3. Guided-filter detail gain (r=8, eps=0.01) on Y: Y -> Y + c_det * a2 * (Y - GF(Y))
      4. Chroma scale: (Cb, Cr) -> (1 + c_sat * a1) * (Cb, Cr)
      5. RGB recon & clamp [0, 1]
    """
    B = y0.shape[0]
    if action.ndim == 1:
        action = action.unsqueeze(0).expand(B, -1)
    if action.shape != (B, D_PIXEL_MIN):
        raise ValueError(f"Expected action shape ({B}, {D_PIXEL_MIN}), got {tuple(action.shape)}")
    if not action.requires_grad and bool((action == 0).all().item()):
        return y0

    a0 = action[:, 0].reshape(B, 1, 1, 1).float()
    a1 = action[:, 1].reshape(B, 1, 1, 1).float()
    a2 = action[:, 2].reshape(B, 1, 1, 1).float()

    y0_c = y0.float().clamp(0.0, 1.0)
    y, cb, cr = rgb_to_ycbcr(y0_c)
    gamma = torch.pow(2.0, -c_exp * a0)
    y_tone = _gamma(y, gamma)

    base = guided_filter_gray(y_tone, y_tone, radius=8, eps=0.01)
    y_out = (y_tone + c_det * a2 * (y_tone - base)).clamp(0.0, 1.0)

    sat_scale = 1.0 + c_sat * a1
    out = ycbcr_to_rgb(y_out, cb * sat_scale, cr * sat_scale)
    if clamp:
        out = out.clamp(0.0, 1.0)

    return out.to(y0.dtype)


def apply_pixel_only_plus_11(
    x: torch.Tensor,
    y0: torch.Tensor,
    action: torch.Tensor,
    *,
    clamp: bool = True,
) -> torch.Tensor:
    """Matched-dim (D=11) strong output-space pixel operator family (identity at a == 0).

    Explicit operator order (Rec.709 RGB/YCbCr, fixed bounds, replicate padding):
      a[0..1]:  Spatial (x, y0) residual & gradient-weighted detail mix:
                  alpha_mix(p) = clamp(1 + 0.45*a0 + 0.35*a1*g_norm(p), 0, 1.35)
                  -> smooth interpolation between x and y0 (identity at a0=a1=0).
      a[2..5]:  4-param smooth luma tone & local contrast on Y:
                  a2: shadow lift   +0.25 * a2 * (1 - Y)^2 * Y
                  a3: midtone gamma  Y^(2^(-0.60 * a3))
                  a4: highlight roll +0.25 * a4 * Y^2 * (1 - Y)
                  a5: local contrast +0.40 * a5 * tanh(4 * (Y - GF_12(Y)))
      a[6..8]:  3-band detail gains (fine r=2, mid r=6, coarse r=16) on Y:
                  +0.55*a6*D_fine + 0.45*a7*D_mid + 0.35*a8*D_coarse
      a[9..10]: 2 chroma/WB controls on (Cb, Cr):
                  a9:  chroma saturation scale (1 + 0.45 * a9)
                  a10: warm/cool tint shift (Cb -= 0.08*a10, Cr += 0.08*a10)
    """
    B = y0.shape[0]
    if action.ndim == 1:
        action = action.unsqueeze(0).expand(B, -1)
    if action.shape != (B, D_PIXEL_PLUS):
        raise ValueError(f"Expected action shape ({B}, {D_PIXEL_PLUS}), got {tuple(action.shape)}")
    if not action.requires_grad and bool((action == 0).all().item()):
        return y0

    a = [action[:, i].reshape(B, 1, 1, 1).float() for i in range(D_PIXEL_PLUS)]
    x_c = x.float().clamp(0.0, 1.0)
    y0_c = y0.float().clamp(0.0, 1.0)

    # 1. Spatial (x, y0) blend
    y_luma0, _, _ = rgb_to_ycbcr(y0_c)
    gx = y_luma0[:, :, :, 1:] - y_luma0[:, :, :, :-1]
    gy = y_luma0[:, :, 1:, :] - y_luma0[:, :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0), mode="replicate") if y_luma0.shape[-1] > 1 else torch.zeros_like(y_luma0)
    gy = F.pad(gy, (0, 0, 0, 1), mode="replicate") if y_luma0.shape[-2] > 1 else torch.zeros_like(y_luma0)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    g_norm = gmag / (gmag.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4) + 1e-4)
    g_norm = g_norm.clamp(0.0, 2.0) / 2.0

    # At a0=0, a1=0 -> weight = 1.0 -> exact y0
    w_blend = (1.0 + 0.45 * a[0] + 0.35 * a[1] * g_norm).clamp(0.0, 1.35)
    rgb = (y0_c + (w_blend - 1.0) * (y0_c - x_c)).clamp(0.0, 1.0)

    # 2. YCbCr tone & local contrast
    y, cb, cr = rgb_to_ycbcr(rgb)
    y_t = _gamma(y, torch.pow(2.0, -0.60 * a[3]))
    y_t = y_t + 0.25 * a[2] * (1.0 - y_t).square() * y_t + 0.25 * a[4] * y_t.square() * (1.0 - y_t)
    y_t = y_t.clamp(0.0, 1.0)

    # 3. 3-band detail + coarse local contrast
    b_fine = _gaussian_blur(y_t, sigma=1.0, radius=2)
    b_mid = _gaussian_blur(y_t, sigma=3.0, radius=6)
    b_coarse = _gaussian_blur(y_t, sigma=8.0, radius=16)
    d_fine = y_t - b_fine
    d_mid = b_fine - b_mid
    d_coarse = b_mid - b_coarse
    gf_base = guided_filter_gray(y_t, y_t, radius=12, eps=0.02)
    d_local = torch.tanh(4.0 * (y_t - gf_base))
    y_out = (
        y_t
        + 0.40 * a[5] * d_local
        + 0.55 * a[6] * d_fine
        + 0.45 * a[7] * d_mid
        + 0.35 * a[8] * d_coarse
    ).clamp(0.0, 1.0)

    # 4. Chroma saturation & warm/cool balance
    sat_s = 1.0 + 0.45 * a[9]
    cb_out = cb * sat_s - 0.08 * a[10]
    cr_out = cr * sat_s + 0.08 * a[10]
    out = ycbcr_to_rgb(y_out, cb_out, cr_out)
    if clamp:
        out = out.clamp(0.0, 1.0)

    return out.to(y0.dtype)


def _laplacian_pyramid_fusion(
    images: List[torch.Tensor],
    weights: List[torch.Tensor],
    levels: int = 5,
    *,
    clamp: bool = True,
) -> torch.Tensor:
    """Mertens et al. (2007) multi-scale Laplacian/Gaussian pyramid fusion."""
    # Cap pyramid depth so spatial dimensions never drop below 4 px
    min_side = min(images[0].shape[-2], images[0].shape[-1])
    max_levels = max(1, int(torch.floor(torch.log2(torch.tensor(float(min_side)))).item()) - 1)
    L = min(levels, max_levels)

    def pyr_down(t: torch.Tensor) -> torch.Tensor:
        blur = _gaussian_blur(t, sigma=1.0, radius=2)
        return F.interpolate(blur, scale_factor=0.5, mode="bilinear", align_corners=False, recompute_scale_factor=False)

    def pyr_up(t: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        up = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
        return _gaussian_blur(up, sigma=1.0, radius=2)

    gauss_w: List[List[torch.Tensor]] = []
    lap_img: List[List[torch.Tensor]] = []
    for img, w in zip(images, weights, strict=True):
        gw = [w]
        gi = [img]
        for _ in range(L - 1):
            gw.append(pyr_down(gw[-1]))
            gi.append(pyr_down(gi[-1]))
        li = []
        for lvl in range(L - 1):
            li.append(gi[lvl] - pyr_up(gi[lvl + 1], gi[lvl].shape[-2:]))
        li.append(gi[-1])
        gauss_w.append(gw)
        lap_img.append(li)

    fused_pyr = []
    for lvl in range(L):
        acc = sum(gauss_w[k][lvl] * lap_img[k][lvl] for k in range(len(images)))
        fused_pyr.append(acc)

    out = fused_pyr[-1]
    for lvl in range(L - 2, -1, -1):
        out = pyr_up(out, fused_pyr[lvl].shape[-2:]) + fused_pyr[lvl]
    return out.clamp(0.0, 1.0) if clamp else out


@torch.no_grad()
def mertens_single_image_fusion(
    y0: torch.Tensor,
    gammas: Sequence[float] = (0.50, 0.75, 1.00, 1.50, 2.00),
    mu_e: float = 0.50,
    sigma_e: float = 0.20,
    w_c: float = 1.0,
    w_s: float = 1.0,
    w_e: float = 1.0,
    levels: int = 5,
    *,
    clamp: bool = True,
) -> torch.Tensor:
    """Explicit reproducible single-image Mertens Exposure Fusion over K virtual gammas."""
    y0_c = y0.float().clamp(0.0, 1.0)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=y0.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)

    imgs: List[torch.Tensor] = []
    raw_w: List[torch.Tensor] = []
    for g in gammas:
        ik = _gamma(y0_c, g).clamp(0.0, 1.0)
        imgs.append(ik)
        yk, _, _ = rgb_to_ycbcr(ik)
        c_k = F.conv2d(F.pad(yk, (1, 1, 1, 1), mode="replicate"), lap_k).abs()
        s_k = ik.std(dim=1, keepdim=True, unbiased=False)
        e_k = torch.exp(-0.5 * ((ik - mu_e) / sigma_e).square()).prod(dim=1, keepdim=True)
        wk = (c_k.clamp_min(1e-6) ** w_c) * (s_k.clamp_min(1e-6) ** w_s) * (e_k.clamp_min(1e-6) ** w_e) + 1e-6
        raw_w.append(wk)

    w_sum = sum(raw_w).clamp_min(1e-8)
    norm_w = [w / w_sum for w in raw_w]
    return _laplacian_pyramid_fusion(imgs, norm_w, levels=levels, clamp=clamp).to(y0.dtype)


@torch.no_grad()
def classical_b1_candidates(
    x: torch.Tensor,
    y0: torch.Tensor,
    n_samples: int = 64,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Generate a reproducible B_1 classical output-space pool (1 backbone forward).

    Always includes exact y0 (index 0) plus balanced samples across:
      - Global & spatially adaptive (x, y0) blend
      - Guided-filter frequency split (r=16, eps=0.01)
      - YCbCr luma/chroma split
      - K=5 virtual-gamma Mertens exposure fusion
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x_c = x.float().clamp(0.0, 1.0)
    y0_c = y0.float().clamp(0.0, 1.0)

    cands: List[Dict[str, object]] = [{"name": "b1_zero", "image": y0, "raw_image": y0}]
    rem = max(0, n_samples - 1)
    n_blend = rem // 4
    n_gf = rem // 4
    n_ycc = rem // 4
    n_mertens = rem - n_blend - n_gf - n_ycc

    # 1. Global / gradient-adaptive blend
    y_luma, _, _ = rgb_to_ycbcr(y0_c)
    gx = F.pad(y_luma[:, :, :, 1:] - y_luma[:, :, :, :-1], (0, 1, 0, 0), mode="replicate") if y_luma.shape[-1] > 1 else torch.zeros_like(y_luma)
    gy = F.pad(y_luma[:, :, 1:, :] - y_luma[:, :, :-1, :], (0, 0, 0, 1), mode="replicate") if y_luma.shape[-2] > 1 else torch.zeros_like(y_luma)
    gn = torch.sqrt(gx * gx + gy * gy + 1e-8)
    gn = (gn / (gn.mean(dim=(-2, -1), keepdim=True) + 1e-4)).clamp(0.0, 2.0) / 2.0
    for i in range(n_blend):
        a0 = float(torch.empty(1).uniform_(0.3, 1.25, generator=rng).item())
        a1 = float(torch.empty(1).uniform_(-0.35, 0.35, generator=rng).item())
        w = (a0 + a1 * gn).clamp(0.0, 1.35)
        raw = x_c + w * (y0_c - x_c)
        cands.append({"name": f"b1_blend_{i}", "image": raw.clamp(0.0, 1.0), "raw_image": raw})

    # 2. Guided-filter frequency split
    base_y0 = guided_filter_gray(y_luma, y0_c, radius=16, eps=0.01)
    base_x = guided_filter_gray(y_luma, x_c, radius=16, eps=0.01)
    det_y0 = y0_c - base_y0
    det_x = x_c - base_x
    for i in range(n_gf):
        ab = float(torch.empty(1).uniform_(0.4, 1.15, generator=rng).item())
        ad = float(torch.empty(1).uniform_(0.5, 1.45, generator=rng).item())
        bd = float(torch.empty(1).uniform_(-0.2, 0.45, generator=rng).item())
        raw = ab * base_y0 + (1.0 - ab) * base_x + ad * det_y0 + bd * det_x
        cands.append({"name": f"b1_gf_{i}", "image": raw.clamp(0.0, 1.0), "raw_image": raw})

    # 3. YCbCr luma/chroma split
    yx, cbx, crx = rgb_to_ycbcr(x_c)
    yy, cby, cry = rgb_to_ycbcr(y0_c)
    for i in range(n_ycc):
        gm = float(torch.empty(1).uniform_(0.65, 1.55, generator=rng).item())
        cs = float(torch.empty(1).uniform_(0.70, 1.35, generator=rng).item())
        cmix = float(torch.empty(1).uniform_(0.0, 1.0, generator=rng).item())
        y_m = torch.pow(yy.clamp(0.0, 1.0), gm)
        cb_m = (cmix * cbx + (1.0 - cmix) * cby) * cs
        cr_m = (cmix * crx + (1.0 - cmix) * cry) * cs
        raw = ycbcr_to_rgb(y_m, cb_m, cr_m)
        cands.append({"name": f"b1_ycc_{i}", "image": raw.clamp(0.0, 1.0), "raw_image": raw})

    # 4. Single-image K=5 Mertens exposure fusion
    for i in range(n_mertens):
        mu_e = float(torch.empty(1).uniform_(0.30, 0.70, generator=rng).item())
        wc = float(torch.empty(1).uniform_(0.2, 1.8, generator=rng).item())
        ws = float(torch.empty(1).uniform_(0.2, 1.8, generator=rng).item())
        we = float(torch.empty(1).uniform_(0.2, 1.8, generator=rng).item())
        raw = mertens_single_image_fusion(y0_c, mu_e=mu_e, w_c=wc, w_s=ws, w_e=we, clamp=False)
        cands.append({"name": f"b1_mertens_{i}", "image": raw.clamp(0.0, 1.0), "raw_image": raw})

    return cands
