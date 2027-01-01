"""Native-resolution evaluation on a separate, optionally paired manifest."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image
import torch

from .backbone import ALL_PROMPT_KEYS, load_frozen_instructir
from .check_pyiqa_cache import model_names, offline_guard
from .data import collect_pixel_hashes, image_pixel_sha256, load_image_tensor, tensor_to_pil
from .eval_adapters import _baseline_metrics, _named_paths, _offline_metrics
from .gates import _resolve_device, load_text_cache
from .lora import LoRAInstructIR
from .metrics import exact_psnr_strength_cap, psnr_batch, ssim_batch
from .mine_pairs import write_report, write_rows

_COLUMNS = "id,scene_id,task,dataset,input_path,gt_path,prompt_key".split(",")


def _manifest(path):
    items = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != _COLUMNS:
            raise ValueError(f"Expected columns {_COLUMNS}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid paired row {reader.line_num}")
            row = {k: v.strip() for k, v in row.items()}
            if any(not v for k, v in row.items() if k != "gt_path"):
                raise ValueError(f"Invalid paired row {reader.line_num}")
            if row["id"] in items or row["prompt_key"] not in ALL_PROMPT_KEYS:
                raise ValueError(f"Duplicate id or invalid prompt_key at row {reader.line_num}")
            size = None
            for k in ("input_path", "gt_path"):
                if row[k]:
                    row[k] = str((path.parent / row[k]).resolve())
                    with Image.open(row[k]) as im:
                        if size and size != im.size:
                            raise ValueError(f"GT size mismatch for {row['id']}")
                        size = im.size
            items[row["id"]] = row
    if not items:
        raise ValueError("Empty paired manifest")
    return items.values()


def _predict(model, x, proto, tile, overlap):
    h, w = x.shape[-2:]
    if not tile or max(h, w) <= tile:
        return model(x, proto)

    def axis(n):
        end = max(0, n - tile)
        i = torch.arange(min(n, tile), device=x.device, dtype=x.dtype)
        ramp = torch.minimum(i + 1, len(i) - i).clamp_max(overlap + 1) / (overlap + 1)
        return [*range(0, end, tile - overlap), end], ramp

    rows, wy = axis(h)
    cols, wx = axis(w)
    weight = wy[:, None] * wx
    total, norm = torch.zeros_like(x), torch.zeros_like(x[:, :1])
    for i in rows:
        for j in cols:
            region = (..., slice(i, i + tile), slice(j, j + tile))
            total[region].addcmul_(model(x[region], proto), weight)
            norm[region].add_(weight)
    return total.div_(norm)


def _y601(rgb):
    # MATLAB / BT.601 studio range, normalized to [0, 1].
    r, g, b = rgb.split(1, dim=1)
    return (16 + 65.481 * r + 128.553 * g + 24.966 * b) / 255


def _scores(y, y0, raw, gt, fr, nr):
    values = _baseline_metrics(y, y0, raw)
    if gt is not None:
        a, b = _y601(y), _y601(gt)
        values.update(psnr_gt=psnr_batch(y, gt), ssim_gt=ssim_batch(y, gt),
                      psnr_y_gt=psnr_batch(a, b), ssim_y_gt=ssim_batch(a, b))
        values.update({name: metric(y, gt) for name, metric in fr.items()})
    values.update({name: metric(y) for name, metric in nr.items()})
    return {k: v.item() for k, v in values.items()}


def _summary(rows):
    groups, images = defaultdict(list), defaultdict(list)
    caps = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        groups[r["adapter"], r["strength"]].append(r)
        images[r["id"]].append(r)
        for budget, cap in r.get("s_max", {}).items():
            caps[r["adapter"]][budget][r["id"]] = cap
    adapters = defaultdict(dict)
    for (name, strength), group in groups.items():
        stats = defaultdict(list)
        for r in group:
            for k, v in r.items():
                if k != "strength" and isinstance(v, (bool, float, int)):
                    stats[k].append(v)
        means = {k: fmean(v) for k, v in stats.items()}
        means["safe_rate"] = means.pop("is_safe_v21")
        if name == "y0":
            baseline = means
        else:
            adapters[name][str(strength)] = means
    quantiles = {}
    for name, budgets in caps.items():
        quantiles[name] = {}
        for budget, per_image in budgets.items():
            p10, p50, p90 = np.percentile(list(per_image.values()), [10, 50, 90]).tolist()
            quantiles[name][budget] = dict(p10=p10, p50=p50, p90=p90)
    bases = {r["id"]: r for r in rows if r["adapter"] == "y0"}

    def headroom(safe_only):
        oracle = {}
        for key, sign in (("psnr_gt", 1), ("lpips", -1)):
            gains = [
                max(sign * (r[key] - base[key]) for r in images[i]
                    if not safe_only or r["adapter"] == "y0" or r["is_safe_v21"])
                for i, base in bases.items() if key in base
            ]
            if gains:
                oracle[key] = fmean(gains)
        return oracle

    n_unique_inputs = len({r.get("input_sha256") or r["input_path"] for r in bases.values()})
    n_unique_gt = len({r.get("gt_sha256") or r["gt_path"] for r in bases.values() if "psnr_gt" in r})
    return dict(n_images=len(images), n_gt=sum("psnr_gt" in r for r in bases.values()),
                n_unique_inputs=n_unique_inputs, n_unique_gt=n_unique_gt,
                y0=baseline, adapters=adapters, s_max=quantiles,
                oracle_headroom=headroom(False), safe_oracle_headroom=headroom(True))


def _numbers(spec, upper=math.inf):
    values = [float(v) for v in (spec.split(",") if isinstance(spec, str) else spec)]
    if not values or len(set(values)) != len(values) or any(not math.isfinite(v) or not 0 <= v <= upper for v in values):
        raise ValueError(f"Expected unique finite numbers in [0, {upper}]")
    return values


@torch.inference_mode()
def eval_paired(
    manifest, cache, out, *, adapters=None, device="cuda", tile=0, tile_overlap=32,
    strengths="0,0.25,0.5,0.75,1.0", psnr_budgets="0.25,0.5,1.0", fr_iqa="", nr_iqa="",
    save_candidates_dir=None, exclude_sources=None,
):
    if tile < 0 or tile_overlap < 0 or (tile and tile_overlap >= tile):
        raise ValueError("Expected tile=0 or 0 <= tile_overlap < tile")
    strengths, budgets = _numbers(strengths, 1), _numbers(psnr_budgets)
    fr, nr = [[n.lower() for n in model_names(spec)] if spec else [] for spec in (fr_iqa, nr_iqa)]
    for name in fr + nr:
        if name.replace("-", "").replace("_", "").startswith(("liqe", "deqa", "qalign", "fgresq")):
            raise ValueError(f"Training or judge IQA is forbidden: {name}")
    if len(set(fr + nr)) != len(fr + nr) or "lpips" in nr:
        raise ValueError("Expected distinct IQA names and LPIPS only as a full-reference metric")
    items = list(_manifest(Path(manifest)))
    excluded = {}
    if exclude_sources:
        srcs = [exclude_sources] if isinstance(exclude_sources, (str, Path)) else exclude_sources
        for group in srcs:
            for tok in str(group).split(","):
                if tok.strip():
                    excluded.update(collect_pixel_hashes(Path(tok.strip())))
    for item in items:
        item["input_sha256"] = image_pixel_sha256(Path(item["input_path"]))
        item["gt_sha256"] = image_pixel_sha256(Path(item["gt_path"])) if item["gt_path"] else ""
        for col in ("input_sha256", "gt_sha256"):
            if item[col] and item[col] in excluded:
                raise ValueError(f"Pixel overlap detected for {item['id']} ({col}) against {excluded[item[col]]}")
    paths = _named_paths(adapters) if adapters else {}
    dev = _resolve_device(device)
    prototypes = load_text_cache(Path(cache))["prototypes"]
    base = load_frozen_instructir(dev)
    models = {}
    for name, path in paths.items():
        config = torch.load(path, map_location="cpu", weights_only=True)["config"]
        if config.get("pref_dim") is not None:
            raise ValueError(f"eval-paired does not support preference-gated adapters: {path}")
        config.pop("assets_sha256")
        model = LoRAInstructIR(base, **config)
        model.load_adapter(path)
        models[name] = model.eval()

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dest = Path(save_candidates_dir) if save_candidates_dir else None
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    rows, index = [], []
    with offline_guard():
        metrics, missing = _offline_metrics(fr + nr, dev)
        if missing:
            raise RuntimeError(f"Missing required offline IQA models: {missing}")
        for name, metric in metrics.items():
            mode = "FR" if name in fr else "NR"
            if getattr(metric, "metric_mode", mode) != mode:
                raise ValueError(f"Expected {mode} IQA model: {name}")
        iqa = [{k: metrics[k] for k in keys} for keys in (fr, nr)]
        for item in items:
            x = load_image_tensor(item["input_path"], device=dev)
            gt = load_image_tensor(item["gt_path"], device=dev) if item["gt_path"] else None
            proto = prototypes[item["prompt_key"]].reshape(1, -1).to(dev)
            y0 = _predict(base, x, proto, tile, tile_overlap).clamp(0, 1)
            baseline = _scores(y0, y0, None, gt, *iqa)
            base_filename = f"{len(rows):08d}.png"
            for name, model in (("y0", base), *models.items()):
                raw = y0 if name == "y0" else _predict(model, x, proto, tile, tile_overlap)
                cand = y0 if name == "y0" else raw.clamp(0, 1)
                caps = {}
                if gt is not None and name != "y0":
                    caps = {str(d): exact_psnr_strength_cap(y0, cand, gt, d).item() for d in budgets}
                for s in ([0.] if name == "y0" else strengths):
                    y, scores = y0, baseline
                    if s:
                        y = torch.lerp(y0, cand, s).clamp_(0, 1)
                        # OOB follows the path from the clipped baseline to the raw adapter output.
                        scores = _scores(y, y0, torch.lerp(y0, raw, s), gt, *iqa)
                    meta = dict(item, adapter=name, strength=s)
                    row = dict(meta, **scores)
                    if caps:
                        row["s_max"] = caps
                    if dest:
                        filename = f"{len(rows):08d}.png" if s else base_filename
                        if s or name == "y0":
                            tensor_to_pil(y).save(dest / filename)
                        index.append(dict(meta, path=filename))
                    rows.append(row)
    if dest:
        write_rows(dest / "index.jsonl", index)
    write_rows(out / "paired_rows.jsonl", rows)
    report = dict(overall=_summary(rows), strengths=strengths, psnr_budgets=budgets, fr_iqa=fr, nr_iqa=nr,
                  tile=tile, tile_overlap=tile_overlap, adapters={k: str(v) for k, v in paths.items()})
    for key in ("dataset", "task"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        report["by_" + key] = {k: _summary(group) for k, group in groups.items()}
    return write_report(out / "paired_report.json", report)
