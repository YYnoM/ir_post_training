"""Feature extraction, label computation, and atomic sharded caching for AIO risk-aware routing."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .backbone import assets_sha256, load_frozen_instructir
from .check_pyiqa_cache import offline_guard
from .data import load_image_tensor
from .eval_adapters import _named_paths, _offline_metrics
from .gates import _resolve_device, load_text_cache
from .lora import compose_lora_backbone
from .metrics import exact_psnr_strength_cap, psnr_batch, safety_penalty_v21, ssim_batch
from .pixels import _hh1_mad, rgb_to_luma
from .route_data import (
    ROUTE_AXES,
    ROUTE_BUDGETS,
    ROUTE_STRENGTHS,
    ROUTE_TASKS,
    PREF_PROFILES,
    VALID_ROUTE_SPLITS,
    file_sha256,
    verify_rows_against_blacklist,
    write_json_atomic,
    load_route_manifest,
)

CACHE_SCHEMA_VERSION = "route_cache_v3"
PHYS_DIM = 50
VIS_DIM = 320
RESP_DIM = 10


def _safe_quantile(t_1d, qs, max_elems=1_000_000):
    if t_1d.numel() > max_elems:
        t_1d = t_1d[::math.ceil(t_1d.numel() / max_elems)]
    return torch.quantile(t_1d, torch.as_tensor(qs, device=t_1d.device, dtype=t_1d.dtype))


def _img_phys_stats(t: torch.Tensor) -> List[float]:
    luma_2d = rgb_to_luma(t)[0, 0]
    luma = luma_2d.flatten()
    q = _safe_quantile(luma, [0.05, 0.25, 0.50, 0.75, 0.95])
    mean_rgb = t.mean((2, 3)).flatten()
    std_rgb = t.std((2, 3)).flatten()
    sat = (t.amax(dim=1) - t.amin(dim=1)).mean()
    gx = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean()
    gy = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs().mean()
    noise = _hh1_mad(rgb_to_luma(t)[:, 0]).mean()
    dark_f = (luma < 0.10).float().mean()
    bright_f = (luma > 0.90).float().mean()
    mid = max(1, luma_2d.shape[0] // 2)
    top, bot = luma_2d[:mid], luma_2d[mid:]
    return [
        float(luma.mean()), float(luma.std()),
        *[float(v) for v in q],
        *[float(v) for v in mean_rgb],
        *[float(v) for v in std_rgb],
        float(sat), float(gx + gy), float(noise),
        float(dark_f), float(bright_f),
        float(top.mean() - bot.mean()),
        float((top < 0.15).float().mean() - (bot < 0.15).float().mean()),
    ]


def compute_stage1_phys(x: torch.Tensor, y0: torch.Tensor, task: str) -> torch.Tensor:
    diff = (y0 - x).abs()
    pdiff = [
        float(diff.mean()),
        float(diff.std()),
        float(_safe_quantile(diff.flatten(), 0.95)),
        float((y0 - x).mean()),
        float(_hh1_mad(rgb_to_luma(y0)[:, 0]).mean() / _hh1_mad(rgb_to_luma(x)[:, 0]).mean().clamp_min(1e-5)),
    ]
    t_oh = [1.0 if task == t else 0.0 for t in ROUTE_TASKS]
    vec = _img_phys_stats(x) + _img_phys_stats(y0) + pdiff + t_oh
    return torch.tensor(vec, dtype=torch.float32)


def compute_stage2_response(y0: torch.Tensor, cand: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    """Analytic 10-dim response computed strictly from the ONE selected expert output."""
    delta = cand - y0
    ad = delta.abs()
    flat = ad.flatten()
    q = _safe_quantile(flat, [0.50, 0.90, 0.99])
    dluma_2d = rgb_to_luma(cand)[0, 0] - rgb_to_luma(y0)[0, 0]
    ad_2d = ad.mean(dim=1)[0]
    mid = max(1, ad_2d.shape[0] // 2)
    oob_mask = (raw < 0.0) | (raw > 1.0)
    oob_mag = torch.maximum(-raw, raw - 1.0).clamp_min(0.0)
    vec = [
        float(delta.square().mean()),
        float(flat.mean()),
        float(dluma_2d.mean()),
        float(q[0]), float(q[1]), float(q[2]),
        float(ad_2d[:mid].mean() - ad_2d[mid:].mean()),
        float(dluma_2d[:mid].mean() - dluma_2d[mid:].mean()),
        float(oob_mask.float().mean()),
        float(oob_mag.amax()),
    ]
    return torch.tensor(vec, dtype=torch.float32)


@torch.inference_mode()
def base_forward_with_features(
    base: torch.nn.Module, x: torch.Tensor, proto: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen InstructIR once and pool valid-region-cropped enc_cond[2] & dec_cond[-1]."""
    H, W = x.shape[-2:]
    captured: Dict[str, torch.Tensor] = {}
    h1 = base.enc_cond[2].register_forward_hook(lambda m, inp, out: captured.__setitem__("e2", out.detach()))
    h2 = base.dec_cond[-1].register_forward_hook(lambda m, inp, out: captured.__setitem__("dl", out.detach()))
    try:
        y0 = base(x, proto).clamp(0.0, 1.0)
    finally:
        h1.remove()
        h2.remove()
    e2 = captured["e2"][:, :, : math.ceil(H / 4), : math.ceil(W / 4)]
    dl = captured["dl"][:, :, :H, :W]
    vis = torch.cat([e2.mean((2, 3)), e2.std((2, 3)), dl.mean((2, 3)), dl.std((2, 3))], dim=1).squeeze(0).float().cpu()
    return y0, vis


def load_route_experts(
    base: torch.nn.Module, adapters: Sequence[str] | str, device: torch.device, axes: Sequence[str] = ROUTE_AXES
) -> Dict[str, torch.nn.Module]:
    paths = _named_paths(adapters)
    missing = [ax for ax in axes if ax not in paths]
    if missing:
        raise ValueError(f"Missing required route adapter(s): {missing} (got {sorted(paths)})")
    return {ax: compose_lora_backbone(base, [(1.0, paths[ax])], device=device).eval() for ax in axes}


def make_lpips_fn(mode: str, device: torch.device) -> Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    mode = (mode or "none").lower().strip()
    if mode == "none":
        return None
    if mode == "pyiqa":
        with offline_guard():
            metrics, missing = _offline_metrics(["lpips"], device)
        if missing:
            raise RuntimeError(f"Missing offline pyiqa lpips: {missing}")
        fn = metrics["lpips"]
        return lambda y, gt: fn(y, gt).reshape(-1)
    if mode == "lpips":
        import lpips as lpips_pkg

        net = lpips_pkg.LPIPS(net="alex", verbose=False).to(device).eval()
        return lambda y, gt: net(2.0 * y - 1.0, 2.0 * gt - 1.0).reshape(-1)
    raise ValueError(f"Unknown lpips_mode '{mode}' (expected none|pyiqa|lpips)")


def policy_fingerprint(cache, adapters, max_side, lpips_mode) -> dict:
    paths = _named_paths(adapters)
    if set(paths) != set(ROUTE_AXES):
        raise ValueError(f"Expected route adapters {ROUTE_AXES}")
    return dict(
        schema_version=CACHE_SCHEMA_VERSION, axes=list(ROUTE_AXES), strengths=list(ROUTE_STRENGTHS),
        budgets=list(ROUTE_BUDGETS), tasks=list(ROUTE_TASKS), profiles={k: list(v) for k, v in PREF_PROFILES.items()},
        max_side=max_side, lpips_mode=lpips_mode, assets_sha256=assets_sha256(),
        text_cache_sha256=file_sha256(Path(cache)), adapter_sha256={ax: file_sha256(paths[ax]) for ax in ROUTE_AXES},
    )


def _config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write_shard_atomic(path: Path, payload: dict) -> str:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    path.with_suffix(".sha256").unlink(missing_ok=True)
    tmp.replace(path)
    digest = file_sha256(path)
    sha_tmp = path.with_suffix(".sha256.tmp")
    sha_tmp.write_text(digest + "\n", encoding="utf-8")
    sha_tmp.replace(path.with_suffix(".sha256"))
    return digest


def verify_shard(path: Path, expected_cfg_hash: Optional[str] = None) -> dict:
    sha_file = path.with_suffix(".sha256")
    if not path.is_file() or not sha_file.is_file():
        raise ValueError(f"Incomplete shard (missing .pt or .sha256): {path}")
    want = sha_file.read_text(encoding="utf-8").strip()
    got = file_sha256(path)
    if got != want:
        raise ValueError(f"Corrupted shard checksum for {path}: expected {want[:12]}, got {got[:12]}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if expected_cfg_hash and data.get("cfg_hash") != expected_cfg_hash:
        raise ValueError(f"Shard config mismatch for {path}")
    return data


def load_route_cache_dir(cache_dir: Path, splits: Optional[Sequence[str]] = None) -> dict:
    cache_dir = Path(cache_dir)
    idx_path = cache_dir / "index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing cache index: {idx_path}")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    cfg_hash = idx["cfg_hash"]
    cfg = idx["config"]
    if (_config_hash(cfg) != cfg_hash or cfg.get("policy_fingerprint") != idx.get("policy_fingerprint")
            or cfg.get("policy_fingerprint", {}).get("schema_version") != CACHE_SCHEMA_VERSION):
        raise ValueError("Invalid or stale route cache policy/config")
    keys = ("phys", "vis", "resp", "d_psnr", "d_ssim", "d_lpips", "is_safe", "s_max", "y0_psnr", "y0_lpips")
    merged: Dict[str, list] = {k: [] for k in keys}
    meta_rows: List[dict] = []
    allowed = set(splits) if splits else None
    shard_digests = idx.get("shard_sha256")
    if not isinstance(shard_digests, dict) or set(shard_digests) != set(idx["shards"]):
        raise ValueError("Missing or mismatched shard_sha256 map in cache index")
    for s_name in idx["shards"]:
        spath = cache_dir / s_name
        if file_sha256(spath) != shard_digests[s_name]:
            raise ValueError(f"Shard digest mismatch against index for {spath}")
        shard = verify_shard(spath, expected_cfg_hash=cfg_hash)
        keep = [i for i, m in enumerate(shard["meta"]) if allowed is None or m.get("split") in allowed]
        if not keep:
            continue
        k_t = torch.tensor(keep, dtype=torch.long)
        for k in keys:
            merged[k].append(shard[k][k_t])
        meta_rows.extend(shard["meta"][i] for i in keep)
    if not meta_rows:
        raise ValueError(f"No samples found in {cache_dir} for splits={splits}")
    out = {k: torch.cat(merged[k], dim=0) for k in keys}
    out["meta"] = meta_rows
    out["config"] = idx["config"]
    return out


@torch.inference_mode()
def build_route_cache(
    manifest: Path,
    cache: Path,
    adapters: Sequence[str] | str,
    out: Path,
    *,
    splits: str = "train,dev",
    allow_cal_test: bool = False,
    max_side: int = 640,
    shard_size: int = 250,
    lpips_mode: str = "none",
    exclude_sources: Sequence[Path | str] | None = None,
    resume: bool = False,
    device: str = "cuda",
) -> dict:
    """Build atomic sharded feature+label cache strictly for train/dev splits."""
    req_splits = [s.strip() for s in splits.split(",")]
    if len(set(req_splits)) != len(req_splits) or not set(req_splits) <= set(VALID_ROUTE_SPLITS):
        raise ValueError("Invalid cache splits")
    if not allow_cal_test and (set(req_splits) & {"cal", "test"}):
        raise ValueError("Refusing to cache cal/test splits via route-cache; use calibrate-router / eval-router")
    all_rows = load_route_manifest(Path(manifest))
    if not set(req_splits) <= {r.get("split") for r in all_rows}:
        raise ValueError(f"Explicit split column with requested splits {req_splits} required")
    items = [r for r in all_rows if r["split"] in req_splits]
    if any(not r["gt_path"] for r in items):
        raise ValueError("route-cache requires paired ground truth for every row")
    verify_rows_against_blacklist(items, exclude_sources)

    policy = policy_fingerprint(cache, adapters, max_side, lpips_mode)
    meta_keys = ("id", "split", "task", "prompt_key", "cluster_id", "input_sha256", "gt_sha256", "scene_id", "dataset")
    rows_digest = _config_hash([[r[k] for k in meta_keys] for r in items])
    cfg = dict(policy_fingerprint=policy, splits=req_splits, shard_size=shard_size,
               manifest_sha256=file_sha256(Path(manifest)), rows_sha256=rows_digest)
    cfg_hash = _config_hash(cfg)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    if resume and index_path.exists():
        old = json.loads(index_path.read_text(encoding="utf-8"))
        if old["cfg_hash"] != cfg_hash or old["n_samples"] != len(items):
            raise ValueError("Resume cache config or sample count mismatch")
    elif not resume:
        index_path.unlink(missing_ok=True)
    dev = _resolve_device(device)
    prototypes = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    experts = load_route_experts(base, adapters, dev)
    lp_fn = make_lpips_fn(lpips_mode, dev)

    n_ax, n_s, n_b = len(ROUTE_AXES), len(ROUTE_STRENGTHS), len(ROUTE_BUDGETS)
    shard_names: List[str] = []
    shard_digests: Dict[str, str] = {}
    n_shards = math.ceil(len(items) / shard_size)
    for si in range(n_shards):
        chunk = items[si * shard_size : (si + 1) * shard_size]
        sname = f"shard_{si:04d}.pt"
        spath = out / sname
        meta = [{k: r[k] for k in meta_keys} for r in chunk]
        if resume and spath.with_suffix(".sha256").exists():
            existing = verify_shard(spath, expected_cfg_hash=cfg_hash)
            if existing["meta"] != meta:
                raise ValueError(f"Resume ordered metadata mismatch in {spath}")
            shard_names.append(sname)
            shard_digests[sname] = file_sha256(spath)
            continue

        B = len(chunk)
        phys = torch.zeros((B, PHYS_DIM), dtype=torch.float32)
        vis = torch.zeros((B, VIS_DIM), dtype=torch.float32)
        resp = torch.zeros((B, n_ax, RESP_DIM), dtype=torch.float32)
        d_psnr = torch.zeros((B, n_ax, n_s), dtype=torch.float32)
        d_ssim = torch.zeros((B, n_ax, n_s), dtype=torch.float32)
        d_lpips = torch.full((B, n_ax, n_s), float("nan"), dtype=torch.float32)
        is_safe = torch.zeros((B, n_ax, n_s), dtype=torch.bool)
        s_max = torch.zeros((B, n_ax, n_b), dtype=torch.float32)
        y0_psnr = torch.zeros(B, dtype=torch.float32)
        y0_lpips = torch.full((B,), float("nan"), dtype=torch.float32)

        for bi, it in enumerate(chunk):
            x = load_image_tensor(Path(it["input_path"]), max_side=max_side, device=dev)
            gt = load_image_tensor(Path(it["gt_path"]), max_side=max_side, device=dev)
            proto = prototypes[it["prompt_key"]].reshape(1, -1).to(dev)
            y0, vis_vec = base_forward_with_features(base, x, proto)
            phys[bi] = compute_stage1_phys(x, y0, it["task"])
            vis[bi] = vis_vec
            p0 = float(psnr_batch(y0, gt).item())
            s0 = float(ssim_batch(y0, gt).item())
            l0 = float(lp_fn(y0, gt).item()) if lp_fn is not None else float("nan")
            y0_psnr[bi], y0_lpips[bi] = p0, l0

            for ai, ax in enumerate(ROUTE_AXES):
                raw = experts[ax](x, proto)
                cand = raw.clamp(0.0, 1.0)
                resp[bi, ai] = compute_stage2_response(y0, cand, raw)
                for b_idx, d_db in enumerate(ROUTE_BUDGETS):
                    s_max[bi, ai, b_idx] = float(exact_psnr_strength_cap(y0, cand, gt, d_db).item())
                ys = torch.cat([torch.lerp(y0, cand, s).clamp_(0.0, 1.0) for s in ROUTE_STRENGTHS], dim=0)
                raws = torch.cat([torch.lerp(y0, raw, s) for s in ROUTE_STRENGTHS], dim=0)
                y0_rep, gt_rep = y0.expand(n_s, -1, -1, -1), gt.expand(n_s, -1, -1, -1)
                d_psnr[bi, ai] = (psnr_batch(ys, gt_rep) - p0).cpu()
                d_ssim[bi, ai] = (ssim_batch(ys, gt_rep) - s0).cpu()
                is_safe[bi, ai] = safety_penalty_v21(ys, y0_rep, y_raw=raws)["is_safe_v21"].cpu()
                if lp_fn is not None:
                    d_lpips[bi, ai] = (l0 - lp_fn(ys, gt_rep)).cpu()  # positive = LPIPS improved

        digest = _write_shard_atomic(spath, dict(
            cfg_hash=cfg_hash, phys=phys, vis=vis, resp=resp, d_psnr=d_psnr, d_ssim=d_ssim,
            d_lpips=d_lpips, is_safe=is_safe, s_max=s_max, y0_psnr=y0_psnr, y0_lpips=y0_lpips, meta=meta,
        ))
        shard_names.append(sname)
        shard_digests[sname] = digest

    index = dict(cfg_hash=cfg_hash, config=cfg, policy_fingerprint=policy, n_samples=len(items),
                 shards=shard_names, shard_sha256=shard_digests)
    write_json_atomic(index_path, index)
    return index
