import json
import math
import re
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from .backbone import load_frozen_instructir
from .data import default_max_side_for_task, load_image_tensor, load_manifest, stratified_select, tensor_to_pil
from .gates import _atomic_write, _resolve_device, load_text_cache
from .judge import BasePairwiseJudge, compute_input_fixed_roi_bank
from .lora import LoRAInstructIR, compose_lora_backbone
from .metrics import safety_penalty_v21


def write_rows(path, rows):
    _atomic_write(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def write_report(path, report):
    _atomic_write(path, json.dumps(report, allow_nan=False, indent=2))
    return report


def dev_inputs(manifest, cache, device, crop_size, limit, seed, adapters=()):
    items = load_manifest(Path(manifest), split="dev")
    if limit:
        items, _ = stratified_select(items, limit, seed)
    for item, x, y0, *context in model_inputs(items, cache, device, crop_size, adapters):
        roi = compute_input_fixed_roi_bank(x, y0)[0]
        yield item, x, y0, roi, *context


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


def _neighbors(proto, vectors, count):
    if vectors is None or count <= 0:
        return
    rows = F.normalize(vectors.to(proto))
    rows = rows[rows.norm(dim=1) > 0]
    sim = (rows @ F.normalize(proto).T).flatten()
    for _ in range(count):
        if not len(rows) or sim.min() > 0.999:
            break
        row = rows[sim.argmin()].unsqueeze(0)
        yield row
        sim = torch.maximum(sim, (rows @ row.T).flatten())


def parse_adapter_mixes(mix_specs, adapters):
    """Resolve name=weight:index+weight:index specifications against the adapter order."""
    mixes = {}
    if isinstance(mix_specs, str):
        mix_specs = mix_specs.split(",") if mix_specs.strip() else ()
    for spec in mix_specs:
        name, _, terms = spec.partition("=")
        name = name.strip()
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or name in mixes or name in ("input", "y0", "adapter0_hflip")
            or name.startswith(("adapter_", "tta_", "prompt_nb_", "mix_")) or name.endswith("_hflip")
        ):
            raise ValueError(f"Duplicate, reserved or invalid mix name: {name!r}")
        paths = []
        for term in re.split(r"(?<=\d)\s*\+", terms.strip()):
            weight, _, index = term.partition(":")
            weight = float(weight)
            index = int(index)
            if not math.isfinite(weight) or not 0 <= index < len(adapters):
                raise ValueError(f"Invalid adapter weight or index: {term!r}")
            paths.append((weight, adapters[index]))
        mixes[name] = paths
    return mixes


def _predictions(base, models, x, proto, vectors, count, tta, adapter_hflips=False, mixes=()):
    for i, model in enumerate(models):
        yield f"adapter_{i}", model(x, proto)
    for name, model in mixes:
        yield f"mix_{name}", model(x, proto)
    if adapter_hflips:
        for i, model in enumerate(models):
            yield f"adapter_{i}_hflip", model(x.flip([-1]), proto).flip([-1])
    for i, row in enumerate(_neighbors(proto, vectors, count)):
        yield f"prompt_nb_{i}", base(x, row)
    if tta:
        for name, dims in (("hflip", [-1]), ("vflip", [-2]), ("rot180", [-2, -1])):
            yield "tta_" + name, base(x.flip(dims), proto).flip(dims)
        if models and not adapter_hflips:
            yield "adapter0_hflip", models[0](x.flip([-1]), proto).flip([-1])


def _select_diverse(pool, seen, dedup_l1, cap, preserve_order=False):
    if dedup_l1 <= 0:
        kept = pool[:cap]
        seen.extend(y for _, y, _ in kept)
        return kept, 0, max(0, len(pool) - len(kept))
    if preserve_order:
        kept, dropped = [], 0
        for i, row in enumerate(pool):
            if len(kept) >= cap:
                return kept, dropped, len(pool) - i
            if any((row[1] - z).abs().mean() < dedup_l1 for z in seen):
                dropped += 1
                continue
            seen.append(row[1])
            kept.append(row)
        return kept, dropped, 0
    rem = sorted(pool, key=lambda row: row[0])
    min_d = [min(((y - z).abs().mean().item() for z in seen), default=float("inf")) for _, y, _ in rem]
    kept, dropped = [], 0
    while rem and len(kept) < cap:
        best_i = max(range(len(rem)), key=lambda i: min_d[i])
        if min_d[best_i] < dedup_l1:
            dropped += len(rem)
            rem.clear()
            break
        chosen = rem.pop(best_i)
        min_d.pop(best_i)
        seen.append(chosen[1])
        kept.append(chosen)
        for i, (_, y, _) in enumerate(rem):
            d = float((y - chosen[1]).abs().mean().item())
            if d < min_d[i]:
                min_d[i] = d
    return kept, dropped, len(rem)


@torch.inference_mode()
def mine_candidates(
    manifest, cache, out, *, adapters=(), adapter_mixes=(), device="cuda", crop_size=256, limit=0, seed=2026,
    include_prompt_neighbors=True, max_prompt_neighbors=2, include_tta=True, adapter_hflips=False,
    dedup_l1=1.0 / 255, max_unsafe_losers=1,
):
    specs = parse_adapter_mixes(adapter_mixes, adapters)
    out = Path(out)
    for folder in ("images", "tensors"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    queue = []
    safe_n = unsafe_n = raw_unsafe_n = unsafe_cap_skipped = gen_n = dedup_n = 0
    per_task_safe, per_task_unsafe = Counter(), Counter()
    for idx, (item, x, y0, roi, base, models, proto, vectors) in enumerate(
        dev_inputs(manifest, cache, device, crop_size, limit, seed, adapters)
    ):
        if idx == 0:
            mixes = [(name, compose_lora_backbone(base, paths)) for name, paths in specs.items()]

        def save(name, y):
            stem = f"{idx:06d}_{name}"
            pt, png = f"tensors/{stem}.pt", f"images/{stem}.png"
            torch.save(y.float().cpu().contiguous().clone(), out / pt)
            tensor_to_pil(y).save(out / png)
            return dict(cand_id=name, source=name, pt_path=pt, png_path=png)

        safe, unsafe = [], []
        count = max_prompt_neighbors if include_prompt_neighbors else 0
        for name, raw in _predictions(base, models, x, proto, vectors, count, include_tta, adapter_hflips, mixes):
            gen_n += 1
            y = raw.clamp(0, 1)
            stats = {k: v.item() if v.numel() == 1 else v.tolist() for k, v in safety_penalty_v21(y, y0, y_raw=raw).items()}
            stats["l1_to_y0"] = float((y - y0).abs().mean().item())
            (safe if stats["is_safe_v21"] else unsafe).append((name, y, stats))
        raw_unsafe_n += len(unsafe)
        unsafe.sort(key=lambda row: (-row[2]["c_total_v21"], row[0]))
        seen_safe = [y0]
        base_safe, other_safe = [], []
        for row in safe:
            primary = row[0].startswith(("adapter_", "mix_")) and not row[0].endswith("_hflip")
            (base_safe if primary else other_safe).append(row)
        kept_base, drop_b, _ = _select_diverse(base_safe, seen_safe, dedup_l1, len(base_safe))
        kept_other, drop_o, _ = _select_diverse(other_safe, seen_safe, dedup_l1, len(other_safe))
        kept_safe, drop_s = kept_base + kept_other, drop_b + drop_o
        if not kept_safe and safe and dedup_l1 > 0:
            distinct = [row for row in safe if not BasePairwiseJudge._is_quantized_identical(row[1], y0)]
            if distinct:
                best_safe = max(distinct, key=lambda row: (row[2]["l1_to_y0"], row[0]))
                kept_safe = [best_safe]
                drop_s = max(0, drop_s - 1)
        # A small localized artifact can cross the safety boundary at negligible global L1.
        kept_unsafe, drop_u, cap_u = _select_diverse(unsafe, [y0], dedup_l1, max_unsafe_losers, preserve_order=True)
        if not kept_unsafe and drop_u and max_unsafe_losers > 0:
            for row in unsafe:
                if BasePairwiseJudge._is_quantized_identical(row[1], y0):
                    continue
                if any((row[1] - y).abs().mean() < dedup_l1 for _, y, _ in kept_unsafe):
                    continue
                kept_unsafe.append(row)
                drop_u -= 1
                if len(kept_unsafe) == max_unsafe_losers:
                    break
        dedup_n += drop_s + drop_u
        unsafe_cap_skipped += cap_u
        safe_n += len(kept_safe)
        unsafe_n += len(kept_unsafe)
        per_task_safe[item.task] += len(kept_safe)
        per_task_unsafe[item.task] += len(kept_unsafe)
        kept = [{**save(name, y), **stats} for name, y, stats in (*kept_safe, *kept_unsafe)]
        inp = save("input", x)
        queue.append(dict(
            id=item.id, scene_id=item.scene_id, task=item.task, prompt_key=item.prompt_key,
            split="dev", roi_box=roi, input_path=inp["pt_path"], input_png=inp["png_path"],
            y0=dict(**save("y0", y0), is_safe_v21=True), candidates=kept,
        ))
    write_rows(out / "candidate_queue.jsonl", queue)
    return write_report(
        out / "mine_report.json",
        dict(
            total_scenes=len(queue), total_generated=gen_n, dedup_dropped=dedup_n,
            safe_candidates=safe_n, unsafe_candidates=unsafe_n,
            raw_unsafe_candidates=raw_unsafe_n, unsafe_cap_skipped=unsafe_cap_skipped,
            per_task_safe=dict(per_task_safe), per_task_unsafe=dict(per_task_unsafe),
        ),
    )
