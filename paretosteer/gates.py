"""Gate A (Judge & Proxy Calibration), Gate B (Reachability & Balanced Search), and Benchmark.

Designed for single-RTX-4090 48-hour feasibility trial (also supports --mock-judge
for fast local GPU dry-run verification before renting/uploading to a 4090 server).
"""

from __future__ import annotations

import hashlib
import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from .backbone import (
    D_INTERNAL,
    SteeredInstructIR,
    ZeroAnchoredPolicy,
    assets_sha256,
    sha256_file,
    load_frozen_instructir,
)
from .data import load_image_tensor, load_manifest, stratified_select
from .judge import (
    BasePairwiseJudge,
    DuelRecord,
    MockJudge,
    get_prompt,
    QwenVLMJudge,
    build_diff_zoom_canvas,
    compute_input_fixed_roi_bank,
)
from .metrics import (
    normalized_deltas,
    r_target_reward,
    safety_penalty,
    ssim_structure_ms,
)
from .pixels import (
    D_PIXEL_MIN,
    D_PIXEL_PLUS,
    _gaussian_blur,
    apply_pixel_only_3,
    apply_pixel_only_plus_11,
    classical_b1_candidates,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)


def _pil_to_data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _resolve_device(device_str: str) -> torch.device:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(device_str)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dev


def _zoom(x, roi):
    left, top, right, bottom = roi
    sx, sy = x.shape[-1] / (right - left), x.shape[-2] / (bottom - top)
    return f"{sx:.1f}x" if abs(sx - sy) < 0.05 else f"{sx:.1f}x horizontal, {sy:.1f}x vertical"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_text_cache(cache_path: Path) -> Dict[str, object]:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if "V_svd" not in payload or "prototypes" not in payload:
        raise ValueError(f"Invalid text cache (missing V_svd/prototypes): {cache_path}")
    return payload


def _make_judge(
    mock_judge: bool,
    model_id: str,
    device: str,
    judge_mode: str,
    judge_device: Optional[str] = None,
) -> BasePairwiseJudge:
    if mock_judge:
        return MockJudge(mode=judge_mode)
    if judge_device is not None:
        device = str(_resolve_device(judge_device))
    return QwenVLMJudge(model_id=model_id, device=device, mode=judge_mode)


def _sample_candidates_uniform(dim: int, n: int, rng: torch.Generator, bound: float = 0.95) -> torch.Tensor:
    """Sample N action vectors with exact zero action at index 0."""
    acts = torch.zeros((n, dim), dtype=torch.float32)
    if n > 1:
        # Mix half moderate-radius and half full-box to cover both interior and boundary modes
        half = (n - 1) // 2
        if half > 0:
            acts[1 : 1 + half].uniform_(-0.45 * bound, 0.45 * bound, generator=rng)
        acts[1 + half :].uniform_(-bound, bound, generator=rng)
    return acts


# ---------------------------------------------------------------------------
# End-to-End Implemented Workload Benchmark (Hour 12-16)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_bench(
    manifest_csv: Path,
    text_cache_path: Path,
    out_dir: Path,
    device: str = "cuda",
    crop_size: int = 256,
    steps: int = 20,
    judge_mode: str = "packed",
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    mock_judge: bool = False,
    judge_device: Optional[str] = None,
) -> Dict[str, object]:
    """Benchmark actual implemented forward, policy, and VLM duel latency + peak VRAM."""
    dev = _resolve_device(device)
    items = load_manifest(manifest_csv, split="dev")
    if not items:
        raise ValueError("No dev items found in manifest")
    cache = load_text_cache(text_cache_path)

    backbone = load_frozen_instructir(device=dev)
    steered = SteeredInstructIR(backbone, cache["V_svd"]).to(dev)
    policy = ZeroAnchoredPolicy(action_dim=D_INTERNAL).to(dev).eval()
    judge_dev = _resolve_device(judge_device) if (judge_device is not None and not mock_judge) else dev
    judge = _make_judge(mock_judge, model_id, str(dev), judge_mode, judge_device)

    item = items[0]
    x = load_image_tensor(item.input_path, crop_size=crop_size, device=dev)
    e = cache["prototypes"][item.prompt_key].to(dev).unsqueeze(0)
    u = torch.tensor([[0.8, 0.0, 0.0]], device=dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    if judge_dev.type == "cuda" and judge_dev != dev:
        torch.cuda.reset_peak_memory_stats(judge_dev)

    # Warmup
    y0 = backbone(x, e)
    policy(x, u, e)
    a0 = torch.full((1, D_INTERNAL), 0.35, device=dev)
    y_s = steered(x, e, a0)
    roi = compute_input_fixed_roi_bank(x, y0)[0]
    _ = judge.duel(x, y_s, y0, roi, "clean_+", y0=y0)
    _sync(dev)
    if judge_dev != dev:
        _sync(judge_dev)

    warm_alloc = warm_reserved = 0.0
    if dev.type == "cuda":
        warm_alloc = torch.cuda.max_memory_allocated(dev) / 1024**3
        warm_reserved = torch.cuda.max_memory_reserved(dev) / 1024**3
        torch.cuda.reset_peak_memory_stats(dev)
    if judge_dev.type == "cuda" and judge_dev != dev:
        torch.cuda.reset_peak_memory_stats(judge_dev)

    def time_fn(fn, n_iters: int) -> Dict[str, float]:
        times = []
        for _ in range(n_iters):
            _sync(dev)
            t0 = time.perf_counter()
            fn()
            _sync(dev)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times, dtype=np.float64)
        return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)), "mean_ms": float(arr.mean())}

    t_native = time_fn(lambda: backbone(x, e), steps)
    t_policy = time_fn(lambda: policy(x, u, e), steps)
    t_steered = time_fn(lambda: steered(x, e, a0), steps)

    duel_times = []
    last_rec: Optional[DuelRecord] = None
    for _ in range(max(4, min(steps, 12))):
        _sync(dev)
        if judge_dev != dev:
            _sync(judge_dev)
        t0 = time.perf_counter()
        last_rec = judge.duel(x, y_s, y0, roi, "clean_+", y0=y0)
        _sync(dev)
        if judge_dev != dev:
            _sync(judge_dev)
        duel_times.append((time.perf_counter() - t0) * 1000.0)

    assert last_rec and not last_rec.skipped_identical and last_rec.n_visual_tokens > 0
    duel_ms = float(np.median(duel_times))
    # Route A (B=4, M=4): 16 bidirectional duels (32 dirs) + 32 steered forwards
    est_route_a_s = (16.0 * duel_ms + 32.0 * t_steered["p50_ms"]) / 1000.0
    # Route B (B=4, M=4): 32 bidirectional duels (64 dirs) + 32 steered forwards
    est_route_b_s = (32.0 * duel_ms + 32.0 * t_steered["p50_ms"]) / 1000.0

    peak_alloc_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    peak_res_gb = float(torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    judge_peak_alloc_gb = (
        float(torch.cuda.max_memory_allocated(judge_dev) / (1024**3))
        if judge_dev.type == "cuda"
        else 0.0
    )

    report = {
        "device": str(dev),
        "judge_device": str(judge_dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "crop_size": crop_size,
        "input_hw": list(x.shape[-2:]),
        "judge_mode": judge_mode,
        "mock_judge": mock_judge,
        "n_policy_params": int(sum(p.numel() for p in policy.parameters())),
        "n_backbone_params": int(sum(p.numel() for p in backbone.parameters())),
        "native_forward": t_native,
        "policy_forward": t_policy,
        "steered_forward": t_steered,
        "bidirectional_duel_p50_ms": duel_ms,
        "n_visual_tokens_per_dir": last_rec.n_visual_tokens if last_rec else 0,
        "n_total_tokens_per_dir": last_rec.n_total_tokens if last_rec else 0,
        "image_grid_thw": last_rec.image_grid_thw if last_rec else None,
        "projected_route_a_32dir_s_per_step": est_route_a_s,
        "projected_route_b_64dir_s_per_step": est_route_b_s,
        "skipped_identical": last_rec.skipped_identical,
        "projection_method": "serial extrapolation",
        "warmup_peak_vram_allocated_gb": warm_alloc,
        "warmup_peak_vram_reserved_gb": warm_reserved,
        "steady_state_peak_vram_allocated_gb": peak_alloc_gb,
        "steady_state_peak_vram_reserved_gb": peak_res_gb,
        "peak_vram_allocated_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_res_gb,
        "judge_peak_vram_allocated_gb": judge_peak_alloc_gb,
        "upstream_assets_sha256": assets_sha256(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Gate A: Judge Calibration, Trap Rejection, C_struct ROC & Sigma Sweep
# ---------------------------------------------------------------------------


def _make_gate_a_traps(
    x: torch.Tensor,
    y0: torch.Tensor,
    roi_box: Tuple[int, int, int, int],
) -> Dict[str, Tuple[torch.Tensor, str, str]]:
    """Construct adversarial traps where frozen y0 MUST beat the corrupted candidate."""
    y0c = y0.float().clamp(0.0, 1.0)
    traps: Dict[str, Tuple[torch.Tensor, str, str]] = {}

    # 1. Over-bright / gray-washed night trap
    gray_wash = (0.28 + 0.72 * torch.pow(y0c.clamp(1e-5, 1.0), 0.50)).clamp(0.0, 1.0)
    traps["over_bright_graywash"] = (gray_wash, "exp_+", "y0")

    # 2. Over-sharpened halo / ringing trap
    blur_s = _gaussian_blur(y0c, sigma=2.5, radius=6)
    halo = (y0c + 2.8 * (y0c - blur_s)).clamp(0.0, 1.0)
    traps["over_sharp_halo"] = (halo, "clean_-", "y0")

    # 3. Waxy plastic over-smoothing trap
    waxy = _gaussian_blur(y0c, sigma=4.0, radius=8).clamp(0.0, 1.0)
    traps["waxy_over_smooth"] = (waxy, "clean_+", "y0")

    # 4. Color bleach / desaturation trap
    yy, cb, cr = rgb_to_ycbcr(y0c)
    bleach = ycbcr_to_rgb(yy, cb * 0.12, cr * 0.12).clamp(0.0, 1.0)
    traps["color_bleach"] = (bleach, "atm_-", "y0")

    # 5. Localized artifact strictly inside the shared ROI box
    x0, y_top, x1, y_bot = roi_box
    local_bad = y0c.clone()
    g = torch.Generator(device="cpu").manual_seed(777)
    noise = torch.randn(
        (1, 3, max(1, y_bot - y_top), max(1, x1 - x0)),
        generator=g,
        dtype=torch.float32,
    ).to(y0c.device)
    local_bad[:, :, y_top:y_bot, x0:x1] = (local_bad[:, :, y_top:y_bot, x0:x1] + 0.18 * noise).clamp(0.0, 1.0)
    traps["local_roi_artifact"] = (local_bad, "qual", "y0")

    return traps


def _make_benign_edits(y0: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Legitimate benign edits used to measure C_struct false-positive rate."""
    y0c = y0.float().clamp(0.0, 1.0)
    benign: Dict[str, torch.Tensor] = {
        "gamma_bright_0.65": torch.pow(y0c.clamp(1e-5, 1.0), 0.65),
        "gamma_dark_1.55": torch.pow(y0c.clamp(1e-5, 1.0), 1.55),
        "wb_warm_15pct": torch.cat([y0c[:, 0:1] * 1.15, y0c[:, 1:2], y0c[:, 2:3] * 0.85], dim=1).clamp(0.0, 1.0),
        "wb_cool_15pct": torch.cat([y0c[:, 0:1] * 0.85, y0c[:, 1:2], y0c[:, 2:3] * 1.15], dim=1).clamp(0.0, 1.0),
        "mild_denoise": (0.7 * y0c + 0.3 * _gaussian_blur(y0c, sigma=0.9, radius=2)).clamp(0.0, 1.0),
    }
    return benign


@torch.no_grad()
def run_gate_a(
    manifest_csv: Path,
    text_cache_path: Path,
    out_dir: Path,
    device: str = "cuda",
    crop_size: int = 256,
    limit: int = 32,
    sigma_scenes: int = 8,
    judge_mode: str = "packed",
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    mock_judge: bool = False,
    seed: int = 123,
    judge_device: Optional[str] = None,
) -> Dict[str, object]:
    """Execute Gate A: VLM trap/consistency calibration, C_struct ROC, sigma sweep & human audit board."""
    dev = _resolve_device(device)
    items, task_counts = stratified_select(load_manifest(manifest_csv, split="dev"), limit, seed)
    if not items:
        raise ValueError("No dev items found in manifest for Gate A")
    cache = load_text_cache(text_cache_path)

    backbone = load_frozen_instructir(device=dev)
    steered = SteeredInstructIR(backbone, cache["V_svd"]).to(dev)
    judge = _make_judge(mock_judge, model_id, str(dev), judge_mode, judge_device)
    rng_np = np.random.default_rng(seed)

    trap_stats: Dict[str, Dict[str, float]] = {}
    all_decisive = 0
    all_consistent = 0
    pos_biases: List[float] = []
    w_pairs: List[float] = []
    identical_zero_ok = 0
    identical_total = 0

    # C_struct ROC collection
    benign_s_ms: Dict[str, List[float]] = {}
    corrupt_s_ms: Dict[str, List[float]] = {}

    # 3-cycle transitivity check & blind human audit rows
    triplets_checked = 0
    cycles_found = 0
    human_rows_html: List[str] = []
    human_answer_key: List[Dict[str, object]] = []

    for idx, item in enumerate(items):
        x = load_image_tensor(item.input_path, crop_size=crop_size, device=dev)
        e = cache["prototypes"][item.prompt_key].to(dev).unsqueeze(0)
        y0 = backbone(x, e).clamp(0.0, 1.0)
        roi_bank = compute_input_fixed_roi_bank(x, y0)
        roi = roi_bank[0]

        # Regime 1: identical pair check
        rec_id = judge.duel(x, y0, y0, roi, "qual", y0=y0)
        identical_total += 1
        if rec_id.m_vlm == 0.0 and rec_id.skipped_identical:
            identical_zero_ok += 1

        # Regimes 2-6: adversarial traps (y0 MUST win -> m_vlm(y0, trap) > 0)
        traps = _make_gate_a_traps(x, y0, roi)
        for tname, (bad_img, pkey, _) in traps.items():
            rec = judge.duel(x, y0, bad_img, roi, pkey, y0=y0)
            st = trap_stats.setdefault(tname, {"n": 0, "correct": 0, "decisive": 0, "consistent": 0, "margin_sum": 0.0})
            if rec.skipped_identical:
                continue
            st["n"] += 1
            if rec.m_vlm > 0.05:
                st["correct"] += 1
            if rec.decisive:
                st["decisive"] += 1
                all_decisive += 1
                if rec.swap_consistent:
                    st["consistent"] += 1
                    all_consistent += 1
            st["margin_sum"] += rec.m_vlm
            pos_biases.append(abs(rec.pos_bias_raw))
            w_pairs.append(rec.w_pair)
            corrupt_s_ms.setdefault(tname, []).append(float(ssim_structure_ms(bad_img, y0).item()))

        # C_struct benign edit check
        for bname, b_img in _make_benign_edits(y0).items():
            benign_s_ms.setdefault(bname, []).append(float(ssim_structure_ms(b_img, y0).item()))

        # Regimes 7-8: subtle internal-vs-pixel pair & 3-cycle transitivity on first 16 scenes
        if idx < min(len(items), 16):
            g_torch = torch.Generator(device="cpu").manual_seed(seed + idx)
            a_int = torch.empty((1, D_INTERNAL)).uniform_(-0.55, 0.55, generator=g_torch).to(dev)
            a_pix = torch.empty((1, D_PIXEL_PLUS)).uniform_(-0.55, 0.55, generator=g_torch).to(dev)
            y_int = steered(x, e, a_int).clamp(0.0, 1.0)
            y_pix = apply_pixel_only_plus_11(x, y0, a_pix).clamp(0.0, 1.0)

            pkey = ["clean_+", "exp_+", "atm_+", "qual"][idx % 4]
            r_ip = judge.duel(x, y_int, y_pix, roi, pkey, y0=y0)
            r_p0 = judge.duel(x, y_pix, y0, roi, pkey, y0=y0)
            r_0i = judge.duel(x, y0, y_int, roi, pkey, y0=y0)
            if all(rec.decisive for rec in (r_ip, r_p0, r_0i)):
                triplets_checked += 1
                margins = (r_ip.m_vlm, r_p0.m_vlm, r_0i.m_vlm)
                if min(margins) > 0 or max(margins) < 0:
                    cycles_found += 1

            flip = bool(rng_np.random() < 0.5)
            left_img, right_img = (y_pix, y_int) if flip else (y_int, y_pix)
            left_lbl, right_lbl = ("pixel_plus", "feature_only") if flip else ("feature_only", "pixel_plus")
            canvas = build_diff_zoom_canvas(x, left_img, right_img, roi, draw_roi_outline=True)
            uri = _pil_to_data_uri(canvas)
            pair_uid = f"gateA_pair_{idx:03d}"
            human_answer_key.append(
                {
                    "pair_uid": pair_uid,
                    "scene_id": item.scene_id,
                    "task": item.task,
                    "prompt_key": pkey,
                    "left": left_lbl,
                    "right": right_lbl,
                    "vlm_margin_left_minus_right": float(-r_ip.m_vlm if flip else r_ip.m_vlm),
                }
            )
            human_rows_html.append(
                f"<div class='card'><h3>{pair_uid} | Prompt: <code>{pkey}</code></h3>"
                f"<p>{get_prompt(pkey, judge_mode)}</p>"
                f"<img src='{uri}' alt='{pair_uid}'/>"
                f"<p>Matched ROI crop ({_zoom(x, roi)} relative to full panel)</p></div>"
            )

    # Sigma discernibility & reward-scale RMS calibration sweep across 3 action groups
    sigmas = (0.04, 0.08, 0.12, 0.18, 0.25)
    group_slices = {"a_res": slice(0, 4), "a_hf": slice(4, 8), "a_txt": slice(8, 11)}
    sigma_sweep = {}
    sigma_items, sigma_counts = stratified_select(items, sigma_scenes, seed + 1)

    for sig in sigmas:
        sig_key = f"{sig:.2f}"
        sigma_sweep[sig_key] = {}
        for gname, gsl in group_slices.items():
            sigma_sweep[sig_key][gname] = {}
            axes = ("clean_+", "exp_+", "atm_+")
            probes = torch.eye(3, device=dev)
            p99_diffs, safe_abs = [], []
            observations = {axis: [] for axis in axes}
            for s_idx, item in enumerate(sigma_items):
                x = load_image_tensor(item.input_path, crop_size=crop_size, device=dev)
                e = cache["prototypes"][item.prompt_key].to(dev).unsqueeze(0)
                y0 = backbone(x, e).clamp(0.0, 1.0)
                roi = compute_input_fixed_roi_bank(x, y0)[0]
                x0, yt, x1, yb = roi

                g_t = torch.Generator(device="cpu").manual_seed(seed * 100 + s_idx)
                eps = torch.zeros((1, D_INTERNAL), dtype=torch.float32)
                sub_d = gsl.stop - gsl.start
                v = torch.randn((1, sub_d), generator=g_t)
                v = v / v.norm().clamp_min(1e-6) * math.sqrt(sub_d)
                eps[:, gsl] = v
                a_p = torch.tanh(sig * eps).to(dev)
                a_m = torch.tanh(-sig * eps).to(dev)

                yp = steered(x, e, a_p).clamp(0.0, 1.0)
                ym = steered(x, e, a_m).clamp(0.0, 1.0)
                roi_diff = (yp[:, :, yt:yb, x0:x1] - ym[:, :, yt:yb, x0:x1]).abs()
                p99_diffs.append(float(torch.quantile(roi_diff.reshape(-1), 0.99).item()))

                sc_p = float(safety_penalty(yp, y0)["c_total"].item())
                sc_m = float(safety_penalty(ym, y0)["c_total"].item())
                safe_abs.append((sc_p - sc_m) ** 2)
                for axis, probe in zip(axes, probes):
                    rec = judge.duel(x, yp, ym, roi, axis, y0=y0)
                    rt_p = r_target_reward(yp, x, y0, probe[None])["r_target"].item()
                    rt_m = r_target_reward(ym, x, y0, probe[None])["r_target"].item()
                    observations[axis].append((rec, (rt_p - rt_m) ** 2))

            for axis, values in observations.items():
                records, tgt_abs = zip(*values)
                vlm_abs = [rec.m_vlm ** 2 for rec in records]
                decisive_cnt = sum(rec.decisive for rec in records)
                consistent_cnt = sum(rec.decisive and rec.swap_consistent for rec in records)
                n_s = max(1, len(p99_diffs))
                sigma_sweep[sig_key][gname][axis] = {
                    "p99_roi_diff_mean": float(np.mean(p99_diffs)),
                    "discernible_ge_4_255_rate": float(np.mean([d >= (4.0 / 255.0) for d in p99_diffs])),
                    "vlm_non_tie_rate": float(decisive_cnt / n_s),
                    "vlm_swap_consistency": consistent_cnt / decisive_cnt if decisive_cnt else None,
                    "rms_delta_vlm": float(math.sqrt(np.mean(vlm_abs))),
                    "rms_delta_target": float(math.sqrt(np.mean(tgt_abs))),
                    "rms_delta_safe": float(math.sqrt(np.mean(safe_abs))),
                }

    # Summarize trap accuracy and C_struct ROC table
    total_traps = sum(int(v["n"]) for v in trap_stats.values())
    total_correct = sum(int(v["correct"]) for v in trap_stats.values())
    trap_acc = float(total_correct / max(1, total_traps))
    swap_cons = all_consistent / all_decisive if all_decisive else None
    mean_pos_bias = float(np.mean(pos_biases)) if pos_biases else 0.0
    mean_w_pair = float(np.mean(w_pairs)) if w_pairs else 0.0

    c_struct_roc = {}
    all_benign_vals = [v for lst in benign_s_ms.values() for v in lst]
    structural = {"over_sharp_halo", "waxy_over_smooth", "local_roi_artifact"}
    all_corrupt_vals = [v for k, lst in corrupt_s_ms.items() if k in structural for v in lst]
    photo = [v for k, lst in corrupt_s_ms.items() if k not in structural for v in lst]
    for tau in (0.85, 0.88, 0.90, 0.92, 0.94):
        fp = float(np.mean([v < tau for v in all_benign_vals])) if all_benign_vals else 0.0
        tp = float(np.mean([v < tau for v in all_corrupt_vals])) if all_corrupt_vals else 0.0
        c_struct_roc[f"{tau:.2f}"] = {"benign_fp_rate": fp, "structural_tp_rate": tp,
                                    "photometric_control_rate": float(np.mean(np.array(photo) < tau)) if photo else None}

    # Provisional 4-tier verdict
    coverage = all_decisive / max(1, total_traps)
    if (trap_acc >= 0.85 and swap_cons is not None and swap_cons >= 0.85 and mean_pos_bias < 0.10
            and identical_zero_ok == identical_total and mean_w_pair >= 0.70 and coverage >= 0.50):
        tier = "A0_PASS_AUTO_PENDING_HUMAN_70PCT"
    elif trap_acc >= 0.75:
        tier = "A1_CALIBRATE_CANVAS_AND_MARGIN"
    elif trap_acc >= 0.65:
        tier = "A2_OR_A3_CONSIDER_7B_OR_HYBRID_GUARD"
    else:
        tier = "A4_KILL_OR_PIVOT_VLM_JUDGE"

    report = {
        "gate": "Gate A",
        "mock_judge": mock_judge,
        "judge_mode": judge_mode,
        "n_scenes": len(items),
        "task_counts": task_counts,
        "total_vlm_directional_calls": judge.total_directional_calls,
        "total_skipped_identical": judge.total_skipped_identical,
        "identical_pair_exact_zero_rate": float(identical_zero_ok / max(1, identical_total)),
        "overall_obvious_trap_accuracy": trap_acc,
        "decisive_swap_consistency": swap_cons,
        "mean_abs_position_bias": mean_pos_bias,
        "mean_full_vocab_mass_w_pair": mean_w_pair,
        "sigma_task_counts": sigma_counts,
        "decisive_coverage": coverage,
        "three_cycle_rate": cycles_found / triplets_checked if triplets_checked else None,
        "triplets_checked": triplets_checked,
        "per_trap_breakdown": {
            k: {
                "n": int(v["n"]),
                "eligible": int(v["n"]),
                "skipped_identical": len(items) - int(v["n"]),
                "coverage": v["n"] / len(items),
                "accuracy": v["correct"] / v["n"] if v["n"] else None,
                "swap_consistency": v["consistent"] / v["decisive"] if v["decisive"] else None,
                "mean_margin": float(v["margin_sum"] / max(1, v["n"])),
            }
            for k, v in trap_stats.items()
        },
        "c_struct_benign_means": {k: float(np.mean(v)) for k, v in benign_s_ms.items()},
        "c_struct_corrupt_means": {k: float(np.mean(v)) for k, v in corrupt_s_ms.items()},
        "c_struct_roc": c_struct_roc,
        "sigma_discernibility_sweep": sigma_sweep,
        "automated_verdict": tier,
        "note": (
            "Human agreement >=70% on nontrivial decisive pairs MUST be audited via "
            "gate_a_human_audit.html before declaring final Gate A PASS."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (out_dir / "gate_a_answer_key.json").write_text(json.dumps(human_answer_key, indent=2), encoding="utf8")
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Gate A Blind Human Audit</title>"
        "<style>body{font-family:sans-serif;max-width:980px;margin:24px auto;background:#111;color:#eee;}"
        ".card{background:#1c1c1c;padding:16px;margin:18px 0;border-radius:8px;}"
        "img{max-width:100%;image-rendering:pixelated;border:1px solid #444;}</style></head><body>"
        "<h1>Gate A Blind Human Audit Board</h1>"
        "<p>For each item, choose Left (A), Right (B), or Tie according to the prompt. "
        "Labels are hidden in gate_a_answer_key.json.</p>"
        + "\n".join(human_rows_html)
        + "</body></html>"
    )
    (out_dir / "gate_a_human_audit.html").write_text(html, encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Gate B: Output-Space Reachability H_x, Balanced 8-Survivor Screening & Audit
# ---------------------------------------------------------------------------


def select_balanced_8_survivors(
    deltas_mat: np.ndarray,
    r_target_scores: np.ndarray,
    c_total_scores: np.ndarray,
    s_ms_scores: np.ndarray,
    rng: np.random.Generator,
) -> List[int]:
    """Codex Round-2 exact 8-survivor balanced mixture per (scene, preference, family):
      1 zero action (index 0)
      2 top target-conditioned deterministic (R_target - 2*C_total)
      2 diverse attribute-space candidates (farthest-point in Delta_3)
      2 uniform random survivors
      1 independent structure/quality candidate (max s_MS among non-zero moved candidates)
    """
    N = len(r_target_scores)
    if N <= 8:
        return list(range(N))

    chosen: List[int] = [0]  # 1. exact zero action
    used = {0}

    def add_best(order: Sequence[int], count: int) -> None:
        added = 0
        for idx in order:
            ii = int(idx)
            if ii not in used:
                chosen.append(ii)
                used.add(ii)
                added += 1
                if added >= count:
                    break

    # 2. Top-2 target-conditioned deterministic
    det_score = r_target_scores - 2.0 * c_total_scores
    add_best(np.argsort(-det_score), 2)

    # 3. 2 diverse attribute-space candidates via greedy farthest-point from chosen set
    for _ in range(2):
        best_idx = -1
        best_dist = -1.0
        for i in range(N):
            if i in used:
                continue
            dists = [float(np.linalg.norm(deltas_mat[i] - deltas_mat[c])) for c in chosen]
            min_d = min(dists)
            if min_d > best_dist:
                best_dist = min_d
                best_idx = i
        if best_idx >= 0:
            chosen.append(best_idx)
            used.add(best_idx)

    # 4. 2 uniform random survivors
    rem = [i for i in range(N) if i not in used]
    rng.shuffle(rem)
    add_best(rem, 2)

    # 5. 1 independent structure/quality candidate among visibly moved candidates
    moved_order = sorted(
        [i for i in range(N) if i not in used],
        key=lambda i: (float(np.linalg.norm(deltas_mat[i])) >= 0.05, float(s_ms_scores[i])),
        reverse=True,
    )
    add_best(moved_order, 1)
    return chosen[:8]


def _single_elimination_winner(
    indices: List[int],
    images: List[torch.Tensor],
    x: torch.Tensor,
    y0: torch.Tensor,
    roi: Tuple[int, int, int, int],
    prompt_key: str,
    judge: BasePairwiseJudge,
    rng: np.random.Generator,
    tie_thresh: float = 0.05,
) -> Tuple[int, int]:
    """Budget-capped single-elimination tournament over <=8 survivors (<=14 directional calls)."""
    bracket = list(indices)
    rng.shuffle(bracket)
    n_ties = 0
    while len(bracket) > 1:
        next_round: List[int] = []
        for i in range(0, len(bracket), 2):
            if i + 1 >= len(bracket):
                next_round.append(bracket[i])
                continue
            ia, ib = bracket[i], bracket[i + 1]
            rec = judge.duel(x, images[ia], images[ib], roi, prompt_key, y0=y0)
            if abs(rec.m_vlm) <= tie_thresh:
                n_ties += 1
                next_round.append(ia if rng.integers(2) else ib)
            else:
                next_round.append(ia if rec.m_vlm > 0 else ib)
        bracket = next_round
    return bracket[0], n_ties


@torch.no_grad()
def _evaluate_family_pool(
    family: str,
    x: torch.Tensor,
    e: torch.Tensor,
    y0: torch.Tensor,
    steered: SteeredInstructIR,
    n_candidates: int,
    seed: int,
) -> List[torch.Tensor]:
    """Generate N matched-budget candidate outputs (index 0 is always exact y0)."""
    dev = x.device
    rng = torch.Generator(device="cpu").manual_seed(seed)
    imgs: List[torch.Tensor] = [y0]
    if family == "b1":
        b1 = classical_b1_candidates(x, y0, n_samples=n_candidates, seed=seed)
        return [c["image"].to(dev) for c in b1]

    if family == "pixel_only":
        acts = _sample_candidates_uniform(D_PIXEL_MIN, n_candidates, rng).to(dev)
        for i in range(1, n_candidates):
            imgs.append(apply_pixel_only_3(y0, acts[i : i + 1]).clamp(0.0, 1.0))
        return imgs

    if family == "pixel_plus":
        acts = _sample_candidates_uniform(D_PIXEL_PLUS, n_candidates, rng).to(dev)
        for i in range(1, n_candidates):
            imgs.append(apply_pixel_only_plus_11(x, y0, acts[i : i + 1]).clamp(0.0, 1.0))
        return imgs

    if family in ("feature_only", "a_res_only", "a_hf_only", "a_txt_only"):
        acts = _sample_candidates_uniform(D_INTERNAL, n_candidates, rng).to(dev)
        if family == "a_res_only":
            acts[:, 4:] = 0.0
        elif family == "a_hf_only":
            acts[:, 0:4] = 0.0
            acts[:, 8:] = 0.0
        elif family == "a_txt_only":
            acts[:, 0:8] = 0.0
        for i in range(1, n_candidates):
            imgs.append(steered(x, e, acts[i : i + 1]).clamp(0.0, 1.0))
        return imgs

    if family == "full":
        acts_int = _sample_candidates_uniform(D_INTERNAL, n_candidates, rng).to(dev)
        acts_pix = _sample_candidates_uniform(D_PIXEL_MIN, n_candidates, rng).to(dev)
        for i in range(1, n_candidates):
            yi = steered(x, e, acts_int[i : i + 1]).clamp(0.0, 1.0)
            imgs.append(apply_pixel_only_3(yi, acts_pix[i : i + 1]).clamp(0.0, 1.0))
        return imgs

    raise ValueError(f"Unknown family '{family}'")


@torch.no_grad()
def _reachability_summary(
    imgs: List[torch.Tensor],
    x: torch.Tensor,
    y0: torch.Tensor,
    safe_thresh: float = 0.02,
) -> Dict[str, object]:
    """Compute output-space reachability H_x metrics under safety constraints."""
    deltas_all = []
    c_totals = []
    s_ms_all = []
    for im in imgs:
        d = normalized_deltas(im, x, y0)
        deltas_all.append([float(d["clean"].item()), float(d["exp"].item()), float(d["atm"].item())])
        sf = safety_penalty(im, y0)
        c_totals.append(float(sf["c_total"].item()))
        s_ms_all.append(float(sf["s_ms"].item()))

    D = np.array(deltas_all, dtype=np.float64)  # (N, 3)
    C = np.array(c_totals, dtype=np.float64)
    S = np.array(s_ms_all, dtype=np.float64)
    safe_mask = C <= safe_thresh
    D_safe = D[safe_mask]

    axis_names = ("clean", "exp", "atm")
    ranges = {}
    isolated = {}
    for j, ax in enumerate(axis_names):
        ranges[ax] = {"min": float(D_safe[:, j].min()), "max": float(D_safe[:, j].max())} if len(D_safe) else None
        other = [k for k in range(3) if k != j]
        iso_mask = (np.abs(D_safe[:, other]) <= 0.25).all(axis=1)
        D_iso = D_safe[iso_mask]
        isolated[ax] = {"min": float(D_iso[:, j].min()), "max": float(D_iso[:, j].max())} if len(D_iso) else None

    # Effective rank of standardized output response matrix D_safe
    sv = np.linalg.svd(D_safe - D_safe.mean(axis=0, keepdims=True), compute_uv=False) if len(D_safe) else np.array([])
    p = sv * sv
    p_sum = float(p.sum())
    if p_sum > 1e-12:
        pn = np.clip(p / p_sum, 1e-12, 1.0)
        eff_rank = float(np.exp(-np.sum(pn * np.log(pn))))
    else:
        eff_rank = 0.0

    return {
        "deltas": D,
        "c_total": C,
        "s_ms": S,
        "safe_fraction": float(safe_mask.mean()),
        "attainable_ranges": ranges,
        "isolated_ranges": isolated,
        "response_singular_values": sv.tolist() if len(sv) else None,
        "response_effective_rank": eff_rank if len(D_safe) else None,
    }


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def _fixed_winner(margin: float) -> str:
    if abs(margin) <= 0.05:
        return "tie"
    return "feature_only" if margin > 0 else "pixel_plus"


def _audit_scores(scores, survivors, winner):
    best = float(scores.max())
    retained = float(scores[survivors].max())
    chosen = float(scores[winner])
    return {
        "best_unscreened_score": best,
        "best_survivor_score": retained,
        "tournament_winner_score": chosen,
        "screening_regret": best - retained,
        "tournament_regret": retained - chosen,
    }


@torch.no_grad()
def run_gate_b(
    manifest_csv: Path,
    text_cache_path: Path,
    out_dir: Path,
    device: str = "cuda",
    crop_size: int = 256,
    limit: int = 24,
    n_candidates: int = 64,
    audit_scenes: int = 4,
    judge_mode: str = "packed",
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    mock_judge: bool = False,
    seed: int = 2026,
    judge_device: Optional[str] = None,
) -> Dict[str, object]:
    """Execute Gate B: Reachability H_x, balanced 8-survivor bracket, unscreened audit & visual board."""
    dev = _resolve_device(device)
    items, task_counts = stratified_select(load_manifest(manifest_csv, split="dev"), limit, seed)
    if not items:
        raise ValueError("No dev items found in manifest for Gate B")
    audit_items, audit_counts = stratified_select(items, audit_scenes, seed + 1)
    audit_ids = {it.id for it in audit_items}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "gate_b_meta.json"
    progress = out_dir / "gate_b_progress.jsonl"
    config = dict(version=1, device=device, crop_size=crop_size, limit=limit, candidates=n_candidates,
                  audit_scenes=audit_scenes, mode=judge_mode, model=model_id, mock=mock_judge, seed=seed,
                  manifest=sha256_file(manifest_csv), cache=sha256_file(text_cache_path),
                  inputs=[(it.id, sha256_file(it.input_path)) for it in items], assets=assets_sha256())
    if judge_device is not None:
        config["judge_device"] = judge_device
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if meta.exists():
        if json.loads(meta.read_text("utf8"))["fingerprint"] != fingerprint:
            raise ValueError("Gate B configuration differs from checkpoint")
    elif progress.exists():
        raise ValueError("Missing Gate B metadata")
    else:
        _atomic_write(meta, json.dumps(dict(fingerprint=fingerprint, config=config), indent=2))
    history = progress.read_text("utf8") if progress.exists() else ""
    completed = [json.loads(line) for line in history.splitlines()]
    if [row["id"] for row in completed] != [it.id for it in items[:len(completed)]]:
        raise ValueError("Invalid Gate B checkpoint order")
    cache = load_text_cache(text_cache_path)

    backbone = load_frozen_instructir(device=dev)
    steered = SteeredInstructIR(backbone, cache["V_svd"]).to(dev)
    judge = _make_judge(mock_judge, model_id, str(dev), judge_mode, judge_device)
    bracket_ties = 0

    # 3 primary single-axis test preferences covering all 3 control axes
    pref_specs: List[Tuple[str, Tuple[float, float, float], str]] = [
        ("clean_+", (1.0, 0.0, 0.0), "clean_+"),
        ("exp_+", (0.0, 1.0, 0.0), "exp_+"),
        ("atm_+", (0.0, 0.0, 1.0), "atm_+"),
    ]
    probe_families = ("a_res_only", "a_hf_only", "a_txt_only", "feature_only", "pixel_only", "pixel_plus", "b1", "full")
    tournament_families = ("feature_only", "pixel_plus", "pixel_only", "b1", "full")

    # Pre-declare exact maximum judge call ceiling before launching:
    max_bracket_calls = len(items) * len(pref_specs) * (len(tournament_families) * 2 * max(0, min(n_candidates, 8) - 1) + 5 * 2)
    max_unscreened_calls = min(len(items), audit_scenes) * 2 * max(0, n_candidates - 1) * 2
    declared_call_ceiling = max_bracket_calls + max_unscreened_calls

    reach_agg: Dict[str, Dict[str, list]] = {
        fam: {"eff_rank": [], "safe_frac": [], "clean_span": [], "exp_span": [], "atm_span": []}
        for fam in probe_families
    }
    matchups: Dict[str, Dict[str, int]] = {
        "feature_vs_pixel_plus": {"win": 0, "tie": 0, "loss": 0},
        "feature_vs_pixel_only": {"win": 0, "tie": 0, "loss": 0},
        "feature_vs_b1": {"win": 0, "tie": 0, "loss": 0},
        "feature_vs_frozen": {"win": 0, "tie": 0, "loss": 0},
        "full_vs_feature": {"win": 0, "tie": 0, "loss": 0},
    }
    matchup_margins: Dict[str, List[float]] = {k: [] for k in matchups}

    unscreened_audit_records: List[Dict[str, object]] = []
    board_cards: List[str] = []
    board_answer_key: List[Dict[str, object]] = []

    def record_match(key: str, margin: float) -> None:
        matchup_margins[key].append(margin)
        if margin > 0.05:
            matchups[key]["win"] += 1
        elif margin < -0.05:
            matchups[key]["loss"] += 1
        else:
            matchups[key]["tie"] += 1

    for row in completed:
        for fam, metrics in row["reach"].items():
            for key, value in metrics.items():
                reach_agg[fam].setdefault(key, []).append(value)
        for key, margins in row["margins"].items():
            for margin in margins:
                record_match(key, margin)
        board_cards.extend(row["cards"])
        board_answer_key.extend(row["answers"])
        unscreened_audit_records.extend(row["audit"])
        judge.total_directional_calls = row["calls"]
        judge.total_skipped_identical = row["skipped"]
        bracket_ties = row["ties"]

    for s_idx, item in enumerate(items):
        if s_idx < len(completed):
            continue
        rng_np = np.random.default_rng(seed + s_idx)
        card_start = len(board_cards)
        audit_start = len(unscreened_audit_records)
        x = load_image_tensor(item.input_path, crop_size=crop_size, device=dev)
        e = cache["prototypes"][item.prompt_key].to(dev).unsqueeze(0)
        y0 = backbone(x, e).clamp(0.0, 1.0)
        roi = compute_input_fixed_roi_bank(x, y0)[0]

        # Generate candidate pools & reachability stats for every family once per scene
        pools: Dict[str, List[torch.Tensor]] = {}
        stats: Dict[str, Dict[str, object]] = {}
        for f_idx, fam in enumerate(probe_families):
            imgs = _evaluate_family_pool(fam, x, e, y0, steered, n_candidates, seed=seed * 1000 + s_idx * 17 + f_idx)
            st = _reachability_summary(imgs, x, y0)
            for key in ("isolated_ranges", "response_singular_values", "attainable_ranges"):
                reach_agg[fam].setdefault(key, []).append(st[key])
            reach_agg[fam]["eff_rank"].append(st["response_effective_rank"])
            reach_agg[fam]["safe_frac"].append(float(st["safe_fraction"]))
            for ax in ("clean", "exp", "atm"):
                r = st["attainable_ranges"][ax]
                reach_agg[fam][f"{ax}_span"].append(float(r["max"] - r["min"]) if r else None)
            if fam in tournament_families:
                pools[fam] = imgs
                stats[fam] = st

        # Balanced 8-survivor tournament per preference
        for p_idx, (pref_name, u_vec, pkey) in enumerate(pref_specs):
            u_t = torch.tensor([u_vec], device=dev, dtype=torch.float32)
            winners: Dict[str, int] = {}
            survivors_map: Dict[str, List[int]] = {}
            for fam in tournament_families:
                imgs = pools[fam]
                r_tgt = np.array(
                    [float(r_target_reward(im, x, y0, u_t)["r_target"].item()) for im in imgs],
                    dtype=np.float64,
                )
                surv = select_balanced_8_survivors(
                    stats[fam]["deltas"],
                    r_tgt,
                    stats[fam]["c_total"],
                    stats[fam]["s_ms"],
                    rng_np,
                )
                survivors_map[fam] = surv
                winners[fam], ties = _single_elimination_winner(surv, imgs, x, y0, roi, pkey, judge, rng_np)
                bracket_ties += ties

            y_feat = pools["feature_only"][winners["feature_only"]]
            y_pp = pools["pixel_plus"][winners["pixel_plus"]]
            y_po = pools["pixel_only"][winners["pixel_only"]]
            y_b1 = pools["b1"][winners["b1"]]
            y_full = pools["full"][winners["full"]]

            m_fp = judge.duel(x, y_feat, y_pp, roi, pkey, y0=y0).m_vlm
            m_fo = judge.duel(x, y_feat, y_po, roi, pkey, y0=y0).m_vlm
            m_fb = judge.duel(x, y_feat, y_b1, roi, pkey, y0=y0).m_vlm
            m_f0 = judge.duel(x, y_feat, y0, roi, pkey, y0=y0).m_vlm
            m_uf = judge.duel(x, y_full, y_feat, roi, pkey, y0=y0).m_vlm

            record_match("feature_vs_pixel_plus", m_fp)
            record_match("feature_vs_pixel_only", m_fo)
            record_match("feature_vs_b1", m_fb)
            record_match("feature_vs_frozen", m_f0)
            record_match("full_vs_feature", m_uf)

            # Blind human visual board card (feature_only vs pixel_plus)
            if len(board_cards) < 36:
                flip = bool(rng_np.random() < 0.5)
                left_img, right_img = (y_pp, y_feat) if flip else (y_feat, y_pp)
                left_lbl, right_lbl = ("pixel_plus", "feature_only") if flip else ("feature_only", "pixel_plus")
                canvas = build_diff_zoom_canvas(x, left_img, right_img, roi, draw_roi_outline=True)
                uid = f"gateB_{s_idx:02d}_{pref_name}"
                board_answer_key.append(
                    {
                        "uid": uid,
                        "scene_id": item.scene_id,
                        "task": item.task,
                        "preference": pref_name,
                        "left": left_lbl,
                        "right": right_lbl,
                        "vlm_margin_feature_minus_pixel_plus": float(m_fp),
                    }
                )
                board_cards.append(
                    f"<div class='card'><h3>{uid} ({item.task}) | Target: <code>{pref_name}</code></h3>"
                    f"<p>{get_prompt(pkey, judge_mode)}</p>"
                    f"<img src='{_pil_to_data_uri(canvas)}' alt='{uid}'/>"
                    f"<p>Matched ROI crop ({_zoom(x, roi)} relative to full panel)</p></div>"
                )

            # Unscreened full-pool audit on stratified scenes (first preference per scene)
            if item.id in audit_ids and p_idx == 0:
                unscr: Dict[str, Dict[str, float]] = {}
                for fam in ("feature_only", "pixel_plus"):
                    scores = [0.0]
                    for i in range(1, len(pools[fam])):
                        scores.append(judge.duel(x, pools[fam][i], y0, roi, pkey, y0=y0).m_vlm)
                    sc_arr = np.array(scores, dtype=np.float64)
                    top3 = set(int(i) for i in np.argsort(-sc_arr)[:3])
                    surv_set = set(survivors_map[fam])
                    recall_top3 = float(len(top3 & surv_set) / max(1, len(top3)))
                    unscr[fam] = _audit_scores(sc_arr, survivors_map[fam], winners[fam])
                    unscr[fam]["top3_recall"] = recall_top3

                def compare(field):
                    return _fixed_winner(unscr["feature_only"][field] - unscr["pixel_plus"][field])

                screened_winner = compare("best_survivor_score")
                unscreened_winner = compare("best_unscreened_score")
                unscreened_audit_records.append(
                    {
                        "scene_id": item.scene_id,
                        "preference": pref_name,
                        "screened_winner": screened_winner,
                        "unscreened_winner": unscreened_winner,
                        "direct_pairwise_winner": _fixed_winner(m_fp),
                        "direct_vs_unscreened_flipped": _fixed_winner(m_fp) != unscreened_winner,
                        "winner_flipped": screened_winner != unscreened_winner,
                        "feature_only": unscr["feature_only"],
                        "pixel_plus": unscr["pixel_plus"],
                    }
                )

        row = dict(
            id=item.id, reach={fam: {k: v[-1] for k, v in vals.items()} for fam, vals in reach_agg.items()},
            margins={k: v[-len(pref_specs):] for k, v in matchup_margins.items()},
            cards=board_cards[card_start:], answers=board_answer_key[card_start:],
            audit=unscreened_audit_records[audit_start:], calls=judge.total_directional_calls,
            skipped=judge.total_skipped_identical, ties=bracket_ties,
        )
        history += json.dumps(row, allow_nan=False) + "\n"
        _atomic_write(progress, history)

    flip_rate = float(np.mean([r["winner_flipped"] for r in unscreened_audit_records])) if unscreened_audit_records else None
    fp_rec = matchups["feature_vs_pixel_plus"]
    fp_non_tie = fp_rec["win"] + fp_rec["loss"]
    fp_win_rate = float(fp_rec["win"] / max(1, fp_non_tie)) if fp_non_tie > 0 else None

    fp_coverage = fp_non_tie / max(1, sum(fp_rec.values()))
    if not audit_items or fp_coverage < 0.30 or fp_non_tie < min(6, len(items)):
        verdict = "INCONCLUSIVE_INSUFFICIENT_EVIDENCE"
    elif flip_rate is not None and flip_rate > 0.35:
        verdict = "INCONCLUSIVE_SCREENING_FLIP"
    elif fp_win_rate >= 0.58 and float(np.mean(matchup_margins["feature_vs_pixel_plus"])) > 0.0:
        verdict = "PROVISIONAL_GO_PENDING_HUMAN_VISUAL_AUDIT"
    elif fp_win_rate >= 0.45:
        verdict = "PIVOT_INVESTIGATE_DOMAIN_DECOMPOSITION_OR_SPATIAL_BACKUP"
    else:
        verdict = "KILL_RQ1_FALSIFIED_PIXEL_BASELINE_DOMINATES"

    report = {
        "gate": "Gate B",
        "mock_judge": mock_judge,
        "judge_mode": judge_mode,
        "n_scenes": len(items),
        "task_counts": task_counts,
        "n_candidates_per_family": n_candidates,
        "declared_vlm_call_ceiling": declared_call_ceiling,
        "actual_vlm_directional_calls": judge.total_directional_calls,
        "total_skipped_identical": judge.total_skipped_identical,
        "audit_task_counts": audit_counts,
        "scene_ids": [item.scene_id for item in items],
        "bracket_ties": bracket_ties,
        "decisive_coverage": fp_coverage,
        "reachability_H_x": {
            fam: {
                k: v if k in ("isolated_ranges", "response_singular_values", "attainable_ranges")
                else (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None)
                for k, v in vals.items()
            } for fam, vals in reach_agg.items()
        },
        "head_to_head_matchups": {
            k: {
                **v,
                "non_tie_win_rate": v["win"] / (v["win"] + v["loss"]) if v["win"] + v["loss"] else None,
                "mean_margin": float(np.mean(matchup_margins[k])) if matchup_margins[k] else 0.0,
            }
            for k, v in matchups.items()
        },
        "unscreened_audit": {
            "n_audit_scenes": len(unscreened_audit_records),
            "winner_flip_rate": flip_rate,
            "mean_feature_regret": float(np.mean([r["feature_only"]["screening_regret"] for r in unscreened_audit_records]))
            if unscreened_audit_records
            else None,
            "mean_pixel_plus_regret": float(np.mean([r["pixel_plus"]["screening_regret"] for r in unscreened_audit_records]))
            if unscreened_audit_records
            else None,
            "records": unscreened_audit_records,
        },
        "automated_verdict": verdict,
        "note": (
            "Independent human verification of gate_b_visual_board.html is mandatory before "
            "advancing to Gate C or full RL training."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_b_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (out_dir / "gate_b_answer_key.json").write_text(json.dumps(board_answer_key, indent=2), encoding="utf8")
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Gate B Blind Visual Board</title>"
        "<style>body{font-family:sans-serif;max-width:980px;margin:24px auto;background:#111;color:#eee;}"
        ".card{background:#1c1c1c;padding:16px;margin:18px 0;border-radius:8px;}"
        "img{max-width:100%;image-rendering:pixelated;border:1px solid #444;}</style></head><body>"
        "<h1>Gate B Blind Visual Comparison Board (Feature-only vs Pixel-only+)</h1>"
        "<p>Each card shows full image with unified ROI box (top) and nearest-neighbor ROI crop (bottom). "
        "Left/Right identities are randomized and stored in gate_b_answer_key.json.</p>"
        + "\n".join(board_cards)
        + "</body></html>"
    )
    (out_dir / "gate_b_visual_board.html").write_text(html, encoding="utf8")
    return report
