"""Evaluate named LoRA adapters on identical crops against the frozen InstructIR output."""

import base64
import html
import io
from pathlib import Path
import random
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from .backbone import _resolve_device, load_frozen_instructir, load_text_cache
from .check_pyiqa_cache import model_names, offline_guard
from .data import (
    VALID_SPLITS,
    _atomic_write,
    default_max_side_for_task,
    load_image_tensor,
    load_manifest,
    scene_cluster_id,
    stratified_select,
    tensor_to_pil,
    write_report,
    write_rows,
)
from .lora import LoRAInstructIR
from .metrics import psnr_batch, safety_penalty_v21, ssim_batch
from .pixels import _hh1_mad, compute_input_fixed_roi_bank, rgb_to_luma

_FAIL_KEYS = ("fail_clip", "fail_oob", "fail_struct", "fail_loc", "fail_halo", "fail_checker", "fail_bleach", "fail_graywash")


def _pil_to_data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def model_inputs(items, cache, device, crop_size, adapters):
    dev = _resolve_device(device)
    text = load_text_cache(Path(cache))
    base = load_frozen_instructir(dev)
    models = []
    for path in adapters:
        cfg = torch.load(path, map_location="cpu", weights_only=True)["config"]
        model = LoRAInstructIR(base, **{k: v for k, v in cfg.items() if k != "assets_sha256"})
        model.load_adapter(path)
        models.append(model.eval())
    for item in items:
        x = load_image_tensor(item.input_path, crop_size, default_max_side_for_task(item.task), dev)
        proto = text["prototypes"][item.prompt_key].reshape(1, -1).to(dev)
        y0 = base(x, proto).clamp(0, 1)
        yield item, x, y0, base, models, proto, text.get("vectors", {}).get(item.prompt_key)


def _named_paths(adapters):
    paths = {}
    if isinstance(adapters, (str, Path)):
        adapters = [adapters]
    for group in adapters:
        for entry in str(group).split(","):
            name, sep, value = entry.strip().partition("=")
            path = Path(value if sep else name)
            if not sep:
                name = path.parent.name if path.stem == "adapter_final" and path.parent.name else path.stem
            if not name or name in ("input", "y0") or name in paths:
                raise ValueError(f"Empty, reserved or duplicate adapter name: {name!r}")
            if not path.is_file():
                raise FileNotFoundError(path)
            paths[name] = path
    if not paths:
        raise ValueError("At least one adapter is required")
    return paths


def _offline_metrics(models, device):
    metrics, unavailable = {}, {}
    for name in model_names(models) if models else ():
        if name.lower() == "liqe":
            raise ValueError("LIQE is the training metric. Choose an independent IQA model.")
        try:
            import pyiqa

            metrics[name] = pyiqa.create_metric(name, device=device).eval()
        except Exception as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"
    return metrics, unavailable


def _baseline_metrics(y, y0, raw):
    ref = y0.expand_as(y)
    safe = safety_penalty_v21(y, ref, y_raw=raw)
    luma = rgb_to_luma(torch.cat((y0, y)))
    grad = sum(luma.diff(dim=d).abs().mean((1, 2, 3)) for d in (2, 3))
    hh1 = _hh1_mad(luma[:, 0])

    def saturation(t):
        return (t.amax(1) - t.amin(1)).mean((1, 2))

    return dict(
        is_safe_v21=safe["is_safe_v21"], c_total_v21=safe["c_total_v21"], c_checker=safe["c_checker"],
        c_oob=safe["c_oob"], dluma=luma[1:].mean((1, 2, 3)) - luma[0].mean(),
        **{k: safe[k] for k in _FAIL_KEYS},
        L1_255=(y - ref).abs().mean((1, 2, 3)) * 255, dgrad_rel=(grad[1:] - grad[0]) / grad[0].clamp_min(1e-6),
        dnoise_rel=(hh1[1:] - hh1[0]) / hh1[0].clamp_min(1e-6),
        dsat=saturation(y) - saturation(y0), psnr_y0=psnr_batch(y, ref), ssim_y0=ssim_batch(y, ref),
    )


def _measure(raw, y0, metrics):
    y = raw.clamp(0, 1)
    ref = y0.expand_as(y)
    values = _baseline_metrics(y, y0, raw)
    for name, metric in metrics.items():
        lower_better = bool(getattr(metric, "lower_better", False))
        scores = torch.stack([metric(t).reshape(()) for t in (y0, *y.split(1))])
        delta = (scores[0] - scores[1:]) if lower_better else (scores[1:] - scores[0])
        values[name] = scores[1:]
        values[f"{name}_y0"] = scores[0].expand_as(scores[1:])
        values[f"{name}_delta"] = delta
        values[f"{name}_win_vs_y0"] = (delta > 0).float()
    flat = y.flatten(1)
    residual = F.normalize((y - ref).flatten(1), dim=1)
    return (
        {k: v.tolist() for k, v in values.items()},
        (torch.cdist(flat, flat, p=1) / flat.size(1)).tolist(),
        (residual @ residual.T).clamp(-1, 1).tolist(),
    )


def _summary(rows, names):
    groups = {}
    for idx, row in enumerate(rows):
        groups.setdefault(scene_cluster_id(row["scene_id"], row.get("task")), []).append(idx)
    clusters = [groups[k] for k in sorted(groups)]
    n_clusters = len(clusters)
    if n_clusters >= 2:
        c_sizes = np.array([len(g) for g in clusters], dtype=np.float64)
        draws = np.random.default_rng(2026).integers(0, n_clusters, size=(400, n_clusters))
        denom = c_sizes[draws].sum(axis=1)
    stats = {}
    for name in names:
        data = [row["adapters"][name] for row in rows]
        means = {key: fmean(d[key] for d in data) for key in data[0]}
        means["safe_rate"] = means.pop("is_safe_v21")
        means["c_checker_max"] = max(d["c_checker"] for d in data)
        for m in [k[:-6] for k in data[0] if k.endswith("_delta")]:
            if n_clusters < 2:
                means[f"{m}_delta_ci95"] = None
            else:
                vals = np.array([d[f"{m}_delta"] for d in data], dtype=np.float64)
                c_sums = np.array([vals[g].sum() for g in clusters], dtype=np.float64)
                lo, hi = np.percentile(c_sums[draws].sum(axis=1) / denom, [2.5, 97.5])
                means[f"{m}_delta_ci95"] = [float(lo), float(hi)]
            means[f"{m}_win_rate_vs_y0"] = means.pop(f"{m}_win_vs_y0")
        stats[name] = means

    def matrix(key):
        return torch.tensor([row[key] for row in rows], dtype=torch.float64).mean(0).tolist()

    return dict(
        n_scenes=len(rows), n_clusters=n_clusters, adapters=stats, matrix_order=list(names),
        pairwise_l1=matrix("pairwise_l1"), residual_cosine=matrix("residual_cosine"),
    )


def _audit_panel(title, tensor, roi):
    im = tensor_to_pil(tensor)
    full = im.copy()
    full.thumbnail((224, 224), Image.Resampling.LANCZOS)
    crop = im.crop(roi)
    crop = crop.resize((min(224, crop.width * 2), min(224, crop.height * 2)), Image.Resampling.BICUBIC)
    return (
        f"<div class='p'><h4>{title}</h4><div class='r'>"
        f"<img src='{_pil_to_data_uri(full)}' alt='{title} full'>"
        f"<img src='{_pil_to_data_uri(crop)}' alt='{title} 2x roi'></div></div>"
    )


def _write_blind_audit(out, split, cards, key):
    page = (
        f"<!doctype html><meta charset=utf-8><title>Blind Adapter Audit ({split})</title>"
        "<style>body{font:14px system-ui;background:#14171c;color:#eee;max-width:1400px;margin:20px auto;padding:0 12px}"
        "section{display:flex;flex-wrap:wrap;gap:10px}.p{background:#1d2128;padding:8px;border-radius:6px}"
        ".r{display:flex;gap:6px;align-items:flex-start}img{display:block;max-height:224px;border:1px solid #333}"
        "article{margin:0 0 24px;padding:0 0 16px;border-bottom:1px solid #2b2f36}h3,h4{margin:0 0 6px}</style>"
        f"<h1>Blind Adapter Audit &middot; {html.escape(split)} ({len(cards)} scenes)</h1>" + "".join(cards)
    )
    _atomic_write(out / "eval_blind_audit.html", page)
    write_report(out / "eval_answer_key.json", key)


def _contact_sheet(path, names, samples):
    size, label = 224, 24
    sheet = Image.new("RGB", (size * (len(names) + 2), label + (size + label) * len(samples)), "#16191e")
    draw = ImageDraw.Draw(sheet)
    for col, name in enumerate(["input", "y0", *names]):
        draw.text((col * size + 6, 5), name, fill="white")
    for row, (title, images) in enumerate(samples.items()):
        top = label + row * (size + label)
        draw.text((6, top + 4), title, fill="#bbd7ec")
        for col, image in enumerate(images):
            sheet.paste(image, (col * size + (size - image.width) // 2, top + label + (size - image.height) // 2))
    sheet.save(path)


@torch.inference_mode()
def eval_adapters(
    manifest, cache, out, *, adapters, splits="dev,confirm", device="cuda", crop_size=256, limit=0, seed=2026,
    pyiqa_models="maniqa-pipal,musiq,topiq_nr", require_all_iqa=False, blind_audit=True,
):
    paths = _named_paths(adapters)
    splits = [s.strip() for s in splits.split(",")]
    if not set(splits) <= VALID_SPLITS or len(set(splits)) != len(splits):
        raise ValueError("Expected unique split names from dev,confirm")
    items = load_manifest(Path(manifest))
    selected = []
    for split in splits:
        subset = [it for it in items if it.split == split]
        if not subset:
            raise ValueError(f"No scenes for requested split {split}")
        selected.extend(stratified_select(subset, limit, seed)[0] if limit else subset)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audit_split = "confirm" if "confirm" in splits else splits[0]
    audit_rng = random.Random(seed)
    rows, samples, audit_cards, audit_key = [], {}, [], []
    with offline_guard():
        metrics, unavailable = _offline_metrics(pyiqa_models, _resolve_device(device))
        if require_all_iqa and (unavailable or not metrics):
            raise RuntimeError(f"Missing required offline IQA models: {unavailable or 'none requested'}")
        inputs = model_inputs(selected, cache, device, crop_size, paths.values())
        for item, x, y0, _, models, proto, _ in inputs:
            raw = torch.cat([model(x, proto) for model in models])
            values, distances, cosines = _measure(raw, y0, metrics)
            rows.append(dict(
                id=item.id, scene_id=item.scene_id, split=item.split, task=item.task,
                adapters={name: {k: v[i] for k, v in values.items()} for i, name in enumerate(paths)},
                pairwise_l1=distances, residual_cosine=cosines,
            ))
            # Keep one representative crop per task and split, independent of the scores.
            title = f"{item.split} / {item.task}"
            if title not in samples:
                images = [tensor_to_pil(t) for t in (x, y0, *raw)]
                for image in images:
                    image.thumbnail((224, 224), Image.Resampling.LANCZOS)
                samples[title] = images
            if blind_audit and item.split == audit_split:
                roi = compute_input_fixed_roi_bank(x, y0)[0]
                cands = [("y0", y0), *zip(paths, raw.split(1))]
                audit_rng.shuffle(cands)
                labels = [chr(65 + j) if j < 26 else f"M{j + 1}" for j in range(len(cands))]
                panels = [_audit_panel("Input", x, roi)] + [
                    _audit_panel(lbl, tensor, roi) for lbl, (_, tensor) in zip(labels, cands)
                ]
                head = html.escape(f"#{len(audit_cards) + 1:02d} | {item.task} | {item.scene_id}")
                audit_cards.append(f"<article><h3>{head}</h3><section>{''.join(panels)}</section></article>")
                audit_key.append(dict(
                    id=item.id, scene_id=item.scene_id, split=item.split, task=item.task,
                    roi_box=list(roi), columns={lbl: name for lbl, (name, _) in zip(labels, cands)},
                ))

    summaries = {}
    for split in splits:
        subset = [r for r in rows if r["split"] == split]
        summaries[split] = _summary(subset, paths)
        summaries[split]["by_task"] = {
            task: _summary([r for r in subset if r["task"] == task], paths)
            for task in sorted({r["task"] for r in subset})
        }
    write_rows(out / "eval_rows.jsonl", rows)
    _contact_sheet(out / "contact_sheet.png", paths, samples)
    if blind_audit:
        _write_blind_audit(out, audit_split, audit_cards, audit_key)
    return write_report(out / "eval_report.json", dict(
        adapters={k: str(v) for k, v in paths.items()}, splits=summaries, crop_size=crop_size, seed=seed,
        iqa_models=list(metrics), unavailable_iqa=unavailable, contact_sheet="contact_sheet.png",
        blind_audit_split=audit_split if blind_audit else None,
        blind_audit_html="eval_blind_audit.html" if blind_audit else None,
        blind_audit_key="eval_answer_key.json" if blind_audit else None,
    ))
