"""Frozen evaluation, scene-clustered bootstrap, and latency/VRAM reporting for AIO routing."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .backbone import load_frozen_instructir
from .data import load_image_tensor
from .gates import _resolve_device, load_text_cache
from .metrics import psnr_batch, safety_penalty_v21, ssim_batch
from .route_cache import (
    base_forward_with_features,
    compute_stage1_phys,
    compute_stage2_response,
    load_route_experts,
    make_lpips_fn,
)
from .route_data import (
    PREF_PROFILES,
    ROUTE_AXES,
    ROUTE_STRENGTHS,
    file_sha256,
    verify_rows_against_blacklist,
    write_json_atomic,
    load_route_manifest,
)
from .router import (
    N_STRENGTHS,
    RouteEnsemble,
    _binom_cdf_le,
    _check_profiles,
    _checkpointed,
    _verify_policy,
    parse_choices,
    resolve_thresholds,
    select_stage1_axis,
    select_stage2_strength,
)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) Clopper-Pearson upper bound on binomial violation rate."""
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_le(n, k, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def scene_bootstrap_ci(
    values: Sequence[float], cluster_ids: Sequence[str], n_boot: int = 2000, seed: int = 2026
) -> dict:
    by_cl: Dict[str, List[float]] = defaultdict(list)
    for v, c in zip(values, cluster_ids):
        if v is not None and math.isfinite(v):
            by_cl[c].append(float(v))
    if not by_cl:
        return dict(mean=None, equal_cluster_mean=None, ci_lo=None, ci_hi=None, n_clusters=0)
    cl_means = np.array([np.mean(vs) for vs in by_cl.values()], dtype=np.float64)
    cl_weights = np.array([len(vs) for vs in by_cl.values()], dtype=np.float64)
    n_c = len(cl_means)
    if n_c == 1:
        return dict(mean=float(cl_means[0]), equal_cluster_mean=float(cl_means[0]), ci_lo=None, ci_hi=None, n_clusters=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = (cl_means[idx] * cl_weights[idx]).sum(axis=1) / cl_weights[idx].sum(axis=1)
    return dict(
        mean=float(np.sum(cl_means * cl_weights) / np.sum(cl_weights)),
        equal_cluster_mean=float(cl_means.mean()),
        ci_lo=float(np.percentile(boot, 2.5)),
        ci_hi=float(np.percentile(boot, 97.5)),
        n_clusters=n_c,
    )


def _violations(rows, d_small=None):
    paired = [r for r in rows if r.get("d_psnr") is not None and math.isfinite(r["d_psnr"])]
    n = len({r["cluster_id"] for r in paired})
    result = dict(n_paired_clusters=n)
    if d_small is not None:
        result["n_paired_images"] = len(paired)
    for name in ("small", "1db"):
        hits = []
        for r in paired:
            budget = d_small if d_small is not None else PREF_PROFILES[r["profile"]][0]
            if r["d_psnr"] < -(budget if name == "small" else 1.0):
                hits.append(r["cluster_id"])
        k = len(set(hits))  # any violation within a physical cluster, across all supplied profiles
        result[f"cluster_viol_{name}_rate"] = k / n if n else None
        result[f"cluster_viol_{name}_cp95_upper"] = clopper_pearson_upper(k, n) if n else None
        if d_small is not None:
            result[f"image_viol_{name}_rate"] = len(hits) / len(paired) if paired else None
    return result


def _summarize_group(rows: List[dict], d_small: float, n_boot: int) -> dict:
    n = len(rows)
    cov = sum(1 for r in rows if r["adapter"] != "y0") / n
    nf = [r["n_fwd"] for r in rows]
    lat = [r["latency_ms"] for r in rows]
    safe = sum(1 for r in rows if r["safe_v21"]) / n
    out = dict(
        **_violations(rows, d_small), cond_edited_viol_1db_rate=None,
        n_images=n,
        n_clusters=len({r["cluster_id"] for r in rows}),
        coverage=cov,
        safe_rate=safe,
        mean_n_fwd=float(np.mean(nf)),
        max_n_fwd=int(max(nf)),
        mean_latency_ms=float(np.mean(lat)),
        axis_counts={ax: sum(1 for r in rows if r["adapter"] == ax) for ax in ("y0", *ROUTE_AXES)},
    )
    paired = [r for r in rows if r.get("d_psnr") is not None and math.isfinite(r["d_psnr"])]
    if paired:
        cids = [r["cluster_id"] for r in paired]
        dp = [r["d_psnr"] for r in paired]
        ds = [r.get("d_ssim") for r in paired]
        edited = [r["d_psnr"] for r in paired if r["adapter"] != "y0"]
        out.update(
            d_psnr=scene_bootstrap_ci(dp, cids, n_boot=n_boot),
            d_ssim=scene_bootstrap_ci(ds, cids, n_boot=n_boot),
            cond_edited_viol_1db_rate=(sum(1 for v in edited if v < -1.0) / len(edited)) if edited else None,
        )
        lp = [r["d_lpips"] for r in paired if r.get("d_lpips") is not None and math.isfinite(r["d_lpips"])]
        if lp:
            lp_cids = [r["cluster_id"] for r in paired if r.get("d_lpips") is not None and math.isfinite(r["d_lpips"])]
            out["d_lpips"] = scene_bootstrap_ci(lp, lp_cids, n_boot=n_boot)
    return out


@torch.inference_mode()
def eval_router(
    manifest: Path,
    cache: Path,
    router_ckpt: Path,
    calibration: Path,
    adapters: Sequence[str] | str,
    out: Path,
    *,
    split: str = "",
    profiles: Optional[str] = None,
    risk_modes: str = "balanced,strict",
    max_side: int = 640,
    lpips_mode: str = "none",
    n_boot: int = 2000,
    exclude_sources: Sequence[Path | str] | None = None,
    device: str = "cuda",
    resume: bool = False,
    allow_non_test: bool = False,
    allow_pooled_fallback: bool = False,
) -> dict:
    """Evaluate frozen calibrated two-stage router with exact forward-count & latency tracking."""
    mode_list = parse_choices(risk_modes, ("balanced", "strict"), "risk_modes")
    if split not in ("", "test") and not allow_non_test:
        raise ValueError("Evaluation requires test split unless --allow-non-test is specified")
    rows = load_route_manifest(Path(manifest), split=split or None)
    if not split and "split" in rows[0]:
        split = "test"
        rows = [r for r in rows if r["split"] == split]
        if not rows:
            raise ValueError("No test rows in evaluation manifest")
    verify_rows_against_blacklist(rows, exclude_sources)
    cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
    dev = _resolve_device(device)
    router = RouteEnsemble.load(Path(router_ckpt), dev)
    policy = _verify_policy(router, cache, adapters, max_side)
    ckpt_sha = file_sha256(Path(router_ckpt))
    if (cal.get("policy_fingerprint") != policy or cal.get("router_ckpt_sha256") != ckpt_sha
            or cal.get("has_lpips") != router.has_lpips):
        raise ValueError("Calibration policy or router checkpoint mismatch")
    raw_td = router.config.get("train_dev_pixel_hashes")
    raw_cal = cal.get("cal_pixel_hashes")
    if not isinstance(raw_td, list) or not raw_td or not isinstance(raw_cal, list) or not raw_cal:
        raise ValueError("Router or calibration artifact missing required pixel-hash provenance")
    if not allow_non_test:
        seen_pixels = set(raw_td) | set(raw_cal)
        for r in rows:
            for col in ("input_sha256", "gt_sha256"):
                if r.get(col) and r[col] in seen_pixels:
                    raise ValueError(f"Evaluation pixel leakage with train/dev/cal for {r['id']} ({col})")
    if profiles is None:
        profiles = ",".join(cal["profiles"])
    prof_list = parse_choices(profiles, PREF_PROFILES, "profiles")
    _check_profiles(prof_list, router.has_lpips)
    if not set(prof_list) <= set(cal["profiles"]):
        raise ValueError("Profile absent from calibration")
    binding = dict(policy_fingerprint=policy, router_ckpt_sha256=ckpt_sha, calibration_sha256=file_sha256(Path(calibration)),
                   manifest_sha256=file_sha256(Path(manifest)), profiles=prof_list, risk_modes=mode_list,
                   split=split, lpips_mode=lpips_mode, allow_pooled_fallback=allow_pooled_fallback, device=str(dev))
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prototypes = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    experts = load_route_experts(base, adapters, dev)
    lp_fn = make_lpips_fn(lpips_mode, dev)

    def now():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter() * 1000

    def evaluate(r):
        x = load_image_tensor(Path(r["input_path"]), max_side=max_side, device=dev)
        gt = load_image_tensor(Path(r["gt_path"]), max_side=max_side, device=dev) if r["gt_path"] else None
        proto = prototypes[r["prompt_key"]].reshape(1, -1).to(dev)
        cid = r.get("cluster_id") or r["scene_id"]

        t0 = now()
        base(x, proto)
        base_ms = now() - t0
        t0 = now()
        y0, vis_vec = base_forward_with_features(base, x, proto)
        phys_vec = compute_stage1_phys(x, y0, r["task"]).to(dev)
        vis_d = vis_vec.to(dev)
        agg1 = router.predict_stage1(phys_vec, vis_d)
        chosen_axes = {p: select_stage1_axis(agg1, p) for p in prof_list}
        t_s1 = now() - t0

        p0 = float(psnr_batch(y0, gt).item()) if gt is not None else None
        s0 = float(ssim_batch(y0, gt).item()) if gt is not None else None
        l0 = float(lp_fn(y0, gt).item()) if (gt is not None and lp_fn is not None) else None

        s2_cache: Dict[int, dict] = {}
        for ax in {a for a in chosen_axes.values() if a is not None}:
            t1 = now()
            raw = experts[ROUTE_AXES[ax]](x, proto)
            cand = raw.clamp(0.0, 1.0)
            resp = compute_stage2_response(y0, cand, raw).to(dev)
            agg2 = router.predict_stage2(phys_vec, vis_d, resp, ax)
            ys = torch.cat([torch.lerp(y0, cand, s).clamp_(0.0, 1.0) for s in ROUTE_STRENGTHS], dim=0)
            raws = torch.cat([torch.lerp(y0, raw, s) for s in ROUTE_STRENGTHS], dim=0)
            safe_v = safety_penalty_v21(ys, y0.expand(N_STRENGTHS, -1, -1, -1), y_raw=raws)["is_safe_v21"].cpu()
            t_s2 = now() - t1
            dp = (psnr_batch(ys, gt.expand(N_STRENGTHS, -1, -1, -1)) - p0).cpu() if gt is not None else None
            ds = (ssim_batch(ys, gt.expand(N_STRENGTHS, -1, -1, -1)) - s0).cpu() if gt is not None else None
            dl = (l0 - lp_fn(ys, gt.expand(N_STRENGTHS, -1, -1, -1))).cpu() if (gt is not None and lp_fn is not None) else None
            s2_cache[ax] = dict(agg2=agg2, safe_v=safe_v, dt_ms=t_s2, dp=dp, ds=ds, dl=dl)

        records = []
        for prof, ax in chosen_axes.items():
            sc = s2_cache.get(ax)
            for mode in mode_list:
                t2 = now()
                thresholds = resolve_thresholds(cal, r["task"], mode, allow_pooled_fallback)
                idx = select_stage2_strength(sc["agg2"], sc["safe_v"], prof, *thresholds) if sc else None
                latency = t_s1 + (sc["dt_ms"] if sc else 0) + (now() - t2)

                def metric(key, baseline):
                    if baseline is None:
                        return None
                    value = float(sc[key][idx]) if idx is not None else 0.0
                    return value if math.isfinite(value) else None

                records.append(dict(
                    id=r["id"], cluster_id=cid, task=r["task"], dataset=r["dataset"], profile=prof, risk_mode=mode,
                    adapter=ROUTE_AXES[ax] if idx is not None else "y0", strength=ROUTE_STRENGTHS[idx] if idx is not None else 0.0,
                    n_fwd=2 if sc else 1, latency_ms=latency, safe_v21=True,
                    forced_abstain=math.inf in thresholds, d_psnr=metric("dp", p0), d_ssim=metric("ds", s0), d_lpips=metric("dl", l0),
                ))
        peak = torch.cuda.max_memory_allocated(dev) / (1024 * 1024) if dev.type == "cuda" else 0.0
        return dict(base_ms=base_ms, stage1_ms=t_s1, peak_mb=peak, records=records)

    warmed = False

    def timed_row(r):
        nonlocal warmed
        if not warmed:
            for _ in range(2):
                evaluate(r)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            warmed = True
        return evaluate(r)

    all_records: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    times = []
    for _, item in _checkpointed(rows, out / "route_eval_progress.jsonl", binding, resume, timed_row):
        times.append((item["base_ms"], item["stage1_ms"], item["peak_mb"]))
        for rec in item["records"]:
            all_records[(rec["profile"], rec["risk_mode"])].append(rec)
    flat_rows = [rec for recs in all_records.values() for rec in recs]
    rows_path = out / "route_eval_rows.jsonl"
    tmp = rows_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in flat_rows:
            f.write(json.dumps(rec, allow_nan=False) + "\n")
    tmp.replace(rows_path)

    summary = dict(
        **binding, manifest=str(manifest), max_side=max_side, n_images=len(rows),
        base_only_mean_latency_ms=float(np.mean([t[0] for t in times])),
        stage1_mean_latency_ms=float(np.mean([t[1] for t in times])),
        shared_peak_vram_mb=max(t[2] for t in times), warmup_passes=2,
        timing_scope="Shared multi-profile stage 1 and per-axis stage 2 plus individual selection. "
                     "Forward counts exclude standalone base timing and warmup. Peak VRAM includes all profiles and metrics.",
        simultaneous_across_profiles={
            mode: dict(
                **_violations([r for r in flat_rows if r["risk_mode"] == mode]),
                by_task={
                    t: _violations([r for r in flat_rows if r["risk_mode"] == mode and r["task"] == t])
                    for t in sorted({r["task"] for r in flat_rows if r["risk_mode"] == mode})
                },
            )
            for mode in mode_list
        },
        results={},
    )
    for (prof, mode), recs in sorted(all_records.items()):
        d_sm, _ = PREF_PROFILES[prof]
        key = f"{prof}/{mode}"
        by_ds = defaultdict(list)
        by_t = defaultdict(list)
        for rec in recs:
            by_ds[rec["dataset"]].append(rec)
            by_t[rec["task"]].append(rec)
        summary["results"][key] = dict(
            overall=_summarize_group(recs, d_sm, n_boot),
            by_task={k: _summarize_group(v, d_sm, n_boot) for k, v in sorted(by_t.items())},
            by_dataset={k: _summarize_group(v, d_sm, n_boot) for k, v in sorted(by_ds.items())},
        )
    write_json_atomic(out / "route_eval_report.json", summary)
    return summary
