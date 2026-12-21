"""Dev-only neural candidate generation."""

import json
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from .backbone import load_frozen_instructir
from .data import (
    load_manifest,
    stratified_select,
    load_image_tensor,
    default_max_side_for_task,
    tensor_to_pil,
)
from .gates import _resolve_device, load_text_cache, _atomic_write
from .judge import compute_input_fixed_roi_bank
from .lora import LoRAInstructIR
from .metrics import safety_penalty_v21


def write_rows(path, rows):
    _atomic_write(
        path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )


def write_report(path, report):
    _atomic_write(path, json.dumps(report, allow_nan=False, indent=2))
    return report


def dev_inputs(manifest, cache, device, crop_size, limit, seed, adapters=()):
    items = load_manifest(Path(manifest), split="dev")
    if limit:
        items, _ = stratified_select(items, limit, seed)
    dev = _resolve_device(device)
    text = load_text_cache(Path(cache))
    base = load_frozen_instructir(dev)
    models = []
    for path in adapters:
        cfg = torch.load(path, map_location="cpu", weights_only=True)["config"]
        model = LoRAInstructIR(
            base, **{k: v for k, v in cfg.items() if k != "assets_sha256"}
        )
        model.load_adapter(path)
        models.append(model.eval())
    for item in items:
        x = load_image_tensor(
            item.input_path, crop_size, default_max_side_for_task(item.task), dev
        )
        proto = text["prototypes"][item.prompt_key].reshape(1, -1).to(dev)
        y0 = base(x, proto).clamp(0, 1)
        roi = compute_input_fixed_roi_bank(x, y0)[0]
        yield (
            item,
            x,
            y0,
            roi,
            base,
            models,
            proto,
            text.get("vectors", {}).get(item.prompt_key),
        )


def _neighbors(proto, vectors, count):
    if vectors is None:
        return
    rows = F.normalize(vectors.to(proto))
    rows = rows[rows.norm(dim=1) > 0]
    similarity = (rows @ F.normalize(proto).T).flatten()
    for _ in range(count):
        if not len(rows) or similarity.min() > 0.999:
            break
        row = rows[similarity.argmin()].unsqueeze(0)
        yield row
        similarity = torch.maximum(similarity, (rows @ row.T).flatten())


def _predictions(base, models, x, proto, vectors, count, tta):
    for i, model in enumerate(models):
        yield f"adapter_{i}", model(x, proto)
    for i, row in enumerate(_neighbors(proto, vectors, count)):
        yield f"prompt_nb_{i}", base(x, row)
    if tta:
        for name, dims in (("hflip", [-1]), ("vflip", [-2]), ("rot180", [-2, -1])):
            yield "tta_" + name, base(x.flip(dims), proto).flip(dims)
        if models:
            yield "adapter0_hflip", models[0](x.flip([-1]), proto).flip([-1])


@torch.inference_mode()
def mine_candidates(
    manifest,
    cache,
    out,
    *,
    adapters=(),
    device="cuda",
    crop_size=256,
    limit=0,
    seed=2026,
    include_prompt_neighbors=True,
    max_prompt_neighbors=2,
    include_tta=True,
    dedup_l1=1.0 / 255,
    max_unsafe_losers=1,
):
    out = Path(out)
    for folder in ("images", "tensors"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    queue = []
    safe_count = unsafe_count = generated_count = dedup_dropped = 0
    per_task_safe = Counter()
    per_task_unsafe = Counter()
    for idx, (item, x, y0, roi, base, models, proto, vectors) in enumerate(
        dev_inputs(manifest, cache, device, crop_size, limit, seed, adapters)
    ):

        def save(name, y):
            stem = f"{idx:06d}_{name}"
            pt = f"tensors/{stem}.pt"
            png = f"images/{stem}.png"
            torch.save(y.float().cpu().contiguous().clone(), out / pt)
            tensor_to_pil(y).save(out / png)
            return dict(cand_id=name, source=name, pt_path=pt, png_path=png)

        safe = []
        unsafe = []
        count = max_prompt_neighbors if include_prompt_neighbors else 0
        for name, raw in _predictions(
            base, models, x, proto, vectors, count, include_tta
        ):
            generated_count += 1
            y = raw.clamp(0, 1)
            stats = {
                k: v.item() if v.numel() == 1 else v.tolist()
                for k, v in safety_penalty_v21(y, y0, y_raw=raw).items()
            }
            stats["l1_to_y0"] = float((y - y0).abs().mean().item())
            (safe if stats["is_safe_v21"] else unsafe).append((name, y, stats))
        unsafe.sort(key=lambda row: -row[2]["c_total_v21"])
        kept = []
        seen = [y0]
        for group, cap in ((safe, len(safe)), (unsafe, max_unsafe_losers)):
            n = 0
            for name, y, stats in group:
                if n >= cap:
                    break
                if any((y - z).abs().mean() < dedup_l1 for z in seen):
                    dedup_dropped += 1
                    continue
                seen.append(y)
                kept.append({**save(name, y), **stats})
                n += 1
            if group is safe:
                safe_count += n
                per_task_safe[item.task] += n
            else:
                unsafe_count += n
                per_task_unsafe[item.task] += n
        inp = save("input", x)
        queue.append(
            dict(
                id=item.id,
                scene_id=item.scene_id,
                task=item.task,
                prompt_key=item.prompt_key,
                split="dev",
                roi_box=roi,
                input_path=inp["pt_path"],
                input_png=inp["png_path"],
                y0=dict(**save("y0", y0), is_safe_v21=True),
                candidates=kept,
            )
        )
    write_rows(out / "candidate_queue.jsonl", queue)
    return write_report(
        out / "mine_report.json",
        dict(
            total_scenes=len(queue),
            total_generated=generated_count,
            dedup_dropped=dedup_dropped,
            safe_candidates=safe_count,
            unsafe_candidates=unsafe_count,
            per_task_safe=dict(per_task_safe),
            per_task_unsafe=dict(per_task_unsafe),
        ),
    )
