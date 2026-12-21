"""Shared single-device LoRA training for dev images and offline pairs."""

import json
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
from .data import load_manifest, load_image_tensor, default_max_side_for_task
from .gates import _atomic_write, _resolve_device, load_text_cache
from .lora import LoRAInstructIR

PREF_LOSSES = ("rwr", "margin", "sc_dpo", "sc_dpo_win")


def _image(path, crop, max_side):
    if path.suffix.lower() != ".pt":
        return load_image_tensor(path, crop_size=crop, max_side=max_side)
    x = torch.load(path, map_location="cpu", weights_only=True)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[:2] != (1, 3):
        raise ValueError(f"Expected a single RGB image in {path}")
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    h, w = x.shape[-2:]
    if max_side and max(h, w) > max_side:
        scale = max_side / max(h, w)
        h, w = max(16, round(h * scale)), max(16, round(w * scale))
        x = F.interpolate(
            x, (h, w), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
    if crop:
        i, j = max(0, (h - crop) // 2), max(0, (w - crop) // 2)
        x = x[:, :, i : i + crop, j : j + crop]
    return x


def _mock(x):
    return 1 + 4 * x.mean((1, 2, 3))


def train_lora_light(
    manifest,
    cache,
    out,
    *,
    device="cuda",
    mock_iqa=False,
    allow_online_iqa=False,
    lift_weight=0.25,
    ref_weight=0.10,
    safe_weight=2.0,
    **options,
):
    items = load_manifest(Path(manifest), split="dev")
    dev = _resolve_device(device)
    with nullcontext() if mock_iqa or allow_online_iqa else offline_guard():
        metric = _mock
        if not mock_iqa:
            import pyiqa

            raw_liqe = (
                pyiqa.create_metric("liqe", as_loss=True, device=dev)
                .eval()
                .requires_grad_(False)
            )

            def metric(t):
                h, w = t.shape[-2:]
                if min(h, w) < 224:
                    t = F.interpolate(
                        t,
                        (max(h, 224), max(w, 224)),
                        mode="bicubic",
                        align_corners=False,
                    ).clamp(0.0, 1.0)
                return raw_liqe(t)

        return _train(
            items,
            cache,
            out,
            str(dev),
            metric=metric,
            lift_weight=lift_weight,
            ref_weight=ref_weight,
            safe_weight=safe_weight,
            **options,
        )


def train_lora_pref(
    manifest, cache, out, *, device="cuda", loss_type="sc_dpo_win", beta=None, **options
):
    if loss_type not in PREF_LOSSES or (beta is not None and beta <= 0):
        raise ValueError("Invalid preference loss or beta")
    path = Path(manifest)
    items = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            for key in ("input_path", "win_path", "lose_path"):
                row[key] = path.parent / row[key]
            items.append(SimpleNamespace(**row))
    return _train(items, cache, out, device, loss_type=loss_type, beta=beta, **options)


def _train(
    items,
    cache,
    out,
    device,
    *,
    crop=256,
    crop_size=None,
    steps=300,
    batch_size=4,
    lr=1e-4,
    rank=8,
    alpha=8.0,
    use_checkpoint=False,
    save_every=100,
    seed=2026,
    metric=None,
    lift_weight=0.25,
    ref_weight=0.05,
    safe_weight=2.0,
    loss_type="light",
    beta=None,
):
    if crop_size is not None:
        crop = crop_size
    if (
        not items
        or min(steps, batch_size, lr, rank, alpha, save_every) <= 0
        or crop < 0
    ):
        raise ValueError("Expected training samples and positive training settings")
    dev = _resolve_device(device)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    protos = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    model = LoRAInstructIR(base, rank, alpha, use_checkpoint=use_checkpoint).train()
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=lr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def read(item, key):
        item_crop = getattr(item, "crop_size", None)
        item_max = getattr(item, "max_side", None)
        return _image(
            getattr(item, key),
            crop if item_crop is None else item_crop,
            default_max_side_for_task(item.task) if item_max is None else item_max,
        )

    betas = {}
    if metric is None:
        if beta is None:
            distances = defaultdict(list)
            for item in items:
                win, lose = read(item, "win_path"), read(item, "lose_path")
                if win.shape != lose.shape:
                    raise ValueError(f"Pair dimensions differ for {item.id}")
                distances[item.task].append(
                    losses.charbonnier_distance(win, lose).item()
                )
            betas = losses.calibrate_task_betas(distances)
        else:
            betas = {item.task: beta for item in items}

    def objective(item):
        x = read(item, "input_path").to(dev)
        text = protos[item.prompt_key].reshape(1, -1).to(dev)
        with torch.no_grad():
            ref = base(x, text).clamp(0, 1)
        raw = model(x, text)
        y = raw.clamp(0, 1)
        kw = dict(y_raw=raw, lambda_ref=ref_weight, lambda_safe=safe_weight)
        if metric is not None:
            return losses.lightweight_liqe_loss(
                y, ref, metric, lambda_lift=lift_weight, **kw
            )
        win = read(item, "win_path").to(dev)
        lose = read(item, "lose_path").to(dev)
        if win.shape != y.shape or lose.shape != y.shape:
            raise ValueError(f"Input and pair dimensions differ for {item.id}")
        kw["quality_weight"] = float(getattr(item, "weight", 1.0))
        if loss_type == "rwr":
            return losses.rwr_loss(y, ref, win, **kw)
        if loss_type == "margin":
            return losses.margin_ranking_loss(y, ref, win, lose, **kw)
        return losses.sc_dpo_loss(
            y,
            ref,
            win,
            lose,
            beta=betas[item.task],
            lambda_win=0.5 if loss_type == "sc_dpo_win" else 0.0,
            **kw,
        )

    with (out / "train.jsonl").open("w", encoding="utf8") as log:
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            stats = defaultdict(float)
            # Accumulate one image at a time to preserve native aspect ratios.
            for item in rng.choices(items, k=batch_size):
                terms = objective(item)
                (terms["loss"] / batch_size).backward()
                for key, value in terms.items():
                    stats[key] += value.detach().item() / batch_size
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.update(step=step, d_ref=stats["l_ref"], grad_norm=norm.item())
            print(json.dumps(stats, allow_nan=False), file=log, flush=True)
            if step % save_every == 0:
                model.save_adapter(out / f"adapter_step_{step}.pt")
    model.save_adapter(out / "adapter_final.pt")
    report = dict(
        steps=steps,
        loss_type=loss_type,
        task_betas=betas,
        trainable_params=model.num_trainable_params(),
        total_params=model.num_total_params(),
        last_step=stats,
        seed=seed,
        batch_size=batch_size,
        lr=lr,
        rank=rank,
        alpha=alpha,
        mock_iqa=metric is _mock,
    )
    _atomic_write(out / "train_report.json", json.dumps(report, indent=2))
    return report
