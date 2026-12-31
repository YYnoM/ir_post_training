import json
import math
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from . import losses
from .backbone import load_frozen_instructir
from .check_pyiqa_cache import offline_guard
from .data import default_max_side_for_task, load_image_tensor, load_manifest, scene_cluster_id
from .gates import _atomic_write, _resolve_device, load_text_cache
from .lora import LoRAInstructIR

PREF_LOSSES = ("rwr", "margin", "sc_dpo", "sc_dpo_win")
LIGHT_DEFAULTS = {
    "liqe": (0.25, 1.0, 0.35),
    "clean": (0.0, 0.0, 0.60),
    "contrast": (0.0, 0.0, 0.35),
    "dehaze_vivid": (0.0, 0.0, 0.35),
    "shadow_lift": (0.0, 0.0, 0.35),
}
# Reference weight, safety weight, learning rate and cosine schedule.
LIGHT_TRAIN_DEFAULTS = {
    "liqe": (0.10, 2.0, 1e-4, False),
    "clean": (0.015, 4.0, 4e-4, True),
    "contrast": (0.015, 4.0, 4e-4, True),
    "dehaze_vivid": (0.005, 5.0, 5e-4, True),
    "shadow_lift": (0.005, 5.0, 5e-4, True),
}


def _image(path, crop, max_side):
    if path.suffix.lower() != ".pt":
        return load_image_tensor(path, crop_size=crop, max_side=max_side)
    x = torch.load(path, map_location="cpu", weights_only=True)
    x = x.unsqueeze(0) if x.ndim == 3 else x
    if x.ndim != 4 or x.shape[:2] != (1, 3):
        raise ValueError(f"Expected a single RGB image in {path}")
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    h, w = x.shape[-2:]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        h, w = max(16, round(h * s)), max(16, round(w * s))
        x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    if crop:
        i, j = max(0, (h - crop) // 2), max(0, (w - crop) // 2)
        x = x[:, :, i : i + crop, j : j + crop]
    return x


def _mock(x):
    return 1 + 4 * x.mean((1, 2, 3))


def sample_training_batches(items, steps, batch_size, seed, task_temp=0.5):
    """Allocate task quotas by scene count, cycling through scenes and then pairs without replacement."""
    if not items or steps <= 0 or batch_size <= 0 or task_temp < 0:
        raise ValueError("Expected samples, positive batch dimensions and nonnegative task temperature")
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for item in items:
        scene = getattr(item, "scene_id", None)
        groups[item.task][scene_cluster_id(item.id if scene is None else scene, item.task)].append(item)

    def cycle(values):
        pool = list(values)
        while True:
            rng.shuffle(pool)
            yield from pool

    tasks = sorted(groups)
    weights = [len(groups[t]) ** task_temp for t in tasks]
    total = sum(weights)
    schedule = []
    cumulative = 0
    for task, weight in zip(tasks, weights):
        cumulative += weight
        end = round(steps * batch_size * cumulative / total)
        schedule.extend([task] * (end - len(schedule)))
    rng.shuffle(schedule)
    scenes = {t: cycle(groups[t]) for t in tasks}
    pairs = {(t, s): cycle(rows) for t in tasks for s, rows in groups[t].items()}
    for start in range(0, len(schedule), batch_size):
        yield [next(pairs[t, next(scenes[t])]) for t in schedule[start : start + batch_size]]


def train_lora_light(
    manifest, cache, out, *, device="cuda", mock_iqa=False, allow_online_iqa=False,
    objective="liqe", lift_weight=None, drop_weight=None, drop_deadband=None,
    ref_weight=None, safe_weight=None, lr=None, cosine_lr=None, **options,
):
    if objective not in losses.LIGHT_OBJECTIVES:
        raise ValueError(f"Unknown light objective: {objective}")
    d_lift, d_drop, d_band = LIGHT_DEFAULTS[objective]
    d_ref, d_safe, d_lr, d_cosine = LIGHT_TRAIN_DEFAULTS[objective]
    ref_weight = d_ref if ref_weight is None else ref_weight
    safe_weight = d_safe if safe_weight is None else safe_weight
    lr = d_lr if lr is None else lr
    cosine_lr = d_cosine if cosine_lr is None else cosine_lr
    lift_weight = d_lift if lift_weight is None else lift_weight
    drop_weight = d_drop if drop_weight is None else drop_weight
    drop_deadband = d_band if drop_deadband is None else drop_deadband
    if any(not math.isfinite(v) or v < 0 for v in (lift_weight, drop_weight, drop_deadband)):
        raise ValueError("Expected nonnegative finite lift_weight, drop_weight, and drop_deadband")
    items = load_manifest(Path(manifest), split="dev")
    dev = _resolve_device(device)
    use_liqe = lift_weight > 0 or drop_weight > 0
    with offline_guard() if use_liqe and not mock_iqa and not allow_online_iqa else nullcontext():
        metric = _mock if use_liqe and mock_iqa else None
        if use_liqe and not mock_iqa:
            import pyiqa

            raw_liqe = pyiqa.create_metric("liqe", as_loss=True, device=dev).eval().requires_grad_(False)

            def metric(t):
                h, w = t.shape[-2:]
                if min(h, w) < 224:
                    t = F.interpolate(t, (max(h, 224), max(w, 224)), mode="bicubic", align_corners=False).clamp(0, 1)
                return raw_liqe(t)

        return _train(
            items, cache, out, str(dev), metric=metric, objective=objective,
            lift_weight=lift_weight, drop_weight=drop_weight, drop_deadband=drop_deadband,
            ref_weight=ref_weight, safe_weight=safe_weight, lr=lr, cosine_lr=cosine_lr, **options,
        )


def train_lora_pref(
    manifest, cache, out, *, device="cuda", loss_type="sc_dpo_win", beta=None,
    exclude_unsafe_pairs=False, cosine_lr=True, **options,
):
    if loss_type not in PREF_LOSSES or (beta is not None and (not math.isfinite(beta) or beta <= 0)):
        raise ValueError("Invalid preference loss or beta")
    path = Path(manifest)
    items = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("split") != "dev":
                raise ValueError(f"Only dev preference pairs are allowed, got split={row.get('split')!r}")
            if row.get("win_is_safe_v21") is not True:
                raise ValueError(f"Unsafe or unverified winner in preference pair {row.get('id', '<unknown>')}")
            for k in ("input_path", "win_path", "lose_path"):
                row[k] = path.parent / row[k]
            items.append(SimpleNamespace(**row))
    excluded_unsafe = 0
    if exclude_unsafe_pairs:
        kept = [it for it in items if getattr(it, "pair_type", None) != "safe_vs_unsafe"]
        if not kept:
            raise ValueError("No trainable pairs remain after excluding safe_vs_unsafe pairs")
        excluded_unsafe = len(items) - len(kept)
        items = kept
    filtered_y0_unsafe = 0
    if loss_type == "rwr":
        kept = [
            it for it in items
            if not (getattr(it, "pair_type", None) == "safe_vs_unsafe" and getattr(it, "win_cand_id", "y0") == "y0")
        ]
        if not kept:
            raise ValueError("RWR has no trainable pairs after filtering baseline wins against unsafe candidates")
        filtered_y0_unsafe = len(items) - len(kept)
        items = kept
    return _train(
        items, cache, out, device, loss_type=loss_type, beta=beta,
        filtered_y0_unsafe_pairs=filtered_y0_unsafe, excluded_unsafe_pairs=excluded_unsafe,
        cosine_lr=cosine_lr, **options,
    )


def _train(
    items, cache, out, device, *, crop=256, crop_size=None, steps=300, batch_size=4, lr=1e-4,
    rank=8, alpha=8.0, use_checkpoint=False, save_every=100, seed=2026,
    metric=None, lift_weight=0.25, drop_weight=1.0, drop_deadband=0.35,
    ref_weight=0.05, safe_weight=2.0, loss_type="light", beta=None,
    filtered_y0_unsafe_pairs=0, excluded_unsafe_pairs=0, objective="liqe", cosine_lr=False,
):
    crop = crop if crop_size is None else crop_size
    nonneg = (lift_weight, drop_weight, drop_deadband, ref_weight, safe_weight)
    if (
        not items or min(steps, batch_size, lr, rank, alpha, save_every) <= 0 or crop < 0
        or any(not math.isfinite(v) or v < 0 for v in nonneg)
        or not all(math.isfinite(v) for v in (lr, alpha))
    ):
        raise ValueError("Expected training samples and valid training settings")
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    protos = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    model = LoRAInstructIR(base, rank, alpha, use_checkpoint=use_checkpoint).train()
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1) if cosine_lr else None
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def read(item, key):
        ic, im = getattr(item, "crop_size", None), getattr(item, "max_side", None)
        return _image(getattr(item, key), crop if ic is None else ic, default_max_side_for_task(item.task) if im is None else im)

    betas = {}
    if loss_type in ("sc_dpo", "sc_dpo_win"):
        if beta is None:
            pos_d, all_d = defaultdict(list), defaultdict(list)
            for item in items:
                win, lose = read(item, "win_path"), read(item, "lose_path")
                if win.shape != lose.shape:
                    raise ValueError(f"Pair dimensions differ for {item.id}")
                dist = losses.charbonnier_distance(win, lose).item()
                all_d[item.task].append(dist)
                if getattr(item, "pair_type", None) != "safe_vs_unsafe":
                    pos_d[item.task].append(dist)
            betas = losses.calibrate_task_betas({t: pos_d[t] or ds for t, ds in all_d.items()})
        else:
            betas = {item.task: beta for item in items}

    def loss_for_item(item):
        x = read(item, "input_path").to(dev)
        text = protos[item.prompt_key].reshape(1, -1).to(dev)
        with torch.no_grad():
            ref = base(x, text).clamp(0, 1)
        raw = model(x, text)
        y = raw.clamp(0, 1)
        kw = dict(y_raw=raw, lambda_ref=ref_weight, lambda_safe=safe_weight)
        if loss_type == "light":
            return losses.lightweight_liqe_loss(
                y, ref, metric, objective=objective, lambda_lift=lift_weight,
                lambda_drop=drop_weight, drop_deadband=drop_deadband, **kw,
            )
        win, lose = read(item, "win_path").to(dev), read(item, "lose_path").to(dev)
        if win.shape != y.shape or lose.shape != y.shape:
            raise ValueError(f"Input and pair dimensions differ for {item.id}")
        kw["quality_weight"] = float(getattr(item, "weight", 1.0))
        if loss_type == "rwr":
            return losses.rwr_loss(y, ref, win, **kw)
        if loss_type == "margin":
            return losses.margin_ranking_loss(y, ref, win, lose, **kw)
        return losses.sc_dpo_loss(y, ref, win, lose, beta=betas[item.task], lambda_win=0.5 if loss_type == "sc_dpo_win" else 0.0, **kw)

    batches = sample_training_batches(items, steps, batch_size, seed)
    with (out / "train.jsonl").open("w", encoding="utf8") as log:
        for step, batch_items in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            stats = defaultdict(float)
            for item in batch_items:
                terms = loss_for_item(item)
                (terms["loss"] / batch_size).backward()
                for k, v in terms.items():
                    stats[k] += v.detach().item() / batch_size
            # Each forward is a singleton. Exclude hinge-only zeros from the logged conditional means.
            if stats.get("pref_active_rate"):
                for key in ("pref_delta_mean", "pref_logit_mean"):
                    stats[key] /= stats["pref_active_rate"]
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            step_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            stats.update(
                step=step, lr=step_lr, d_ref=stats["l_ref"], grad_norm=norm, grad_clipped=float(norm > 1.0),
            )
            print(json.dumps(stats, allow_nan=False), file=log, flush=True)
            if step % save_every == 0:
                model.save_adapter(out / f"adapter_step_{step}.pt")
    model.save_adapter(out / "adapter_final.pt")
    report = dict(
        steps=steps, loss_type=loss_type, task_betas=betas,
        filtered_y0_unsafe_pairs=filtered_y0_unsafe_pairs,
        filtered_baseline_win_vs_unsafe=filtered_y0_unsafe_pairs,
        excluded_unsafe_pairs=excluded_unsafe_pairs,
        trainable_params=model.num_trainable_params(), total_params=model.num_total_params(),
        last_step=stats, seed=seed, batch_size=batch_size, lr=lr,
        cosine_lr=bool(cosine_lr), final_lr=float(optimizer.param_groups[0]["lr"]),
        rank=rank, alpha=alpha, mock_iqa=metric is _mock,
    )
    if loss_type == "light":
        report.update(
            objective=objective, lift_weight=lift_weight,
            drop_weight=drop_weight, drop_deadband=drop_deadband,
            ref_weight=ref_weight, safe_weight=safe_weight,
        )
    _atomic_write(out / "train_report.json", json.dumps(report, indent=2))
    return report
