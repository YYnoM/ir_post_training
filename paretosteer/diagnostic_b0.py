"""Dev-only reachability, safety, blind board and cached IQA audit."""

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from .backbone import (
    ID_TASKS,
    SteeredInstructIR,
    build_centered_svd_basis,
    load_frozen_instructir,
)
from .data import (
    load_manifest,
    stratified_select,
    load_image_tensor,
    default_max_side_for_task,
    tensor_to_pil,
)
from .gates import (
    _atomic_write,
    _resolve_device,
    _make_gate_a_traps,
    _make_benign_edits,
    load_text_cache,
    _pil_to_data_uri,
    _sync,
)
from .judge import compute_input_fixed_roi_bank
from .metrics import (
    AXIS_NAMES,
    normalized_deltas,
    r_target_reward,
    safety_penalty,
    safety_penalty_v2,
)
from .pixels import (
    classical_b1_candidates,
    apply_pixel_only_3,
    apply_pixel_only_plus_11,
)

AXES = {
    f"{a}_{sign}": (i, s)
    for i, a in enumerate(AXIS_NAMES)
    for sign, s in [("+", 1), ("-", -1)]
}
PAIR = ("feature_only", "pixel_plus")
MASKS = {
    "a_res_only": slice(0, 4),
    "a_hf_only": slice(4, 8),
    "a_txt_only": slice(8, 11),
}
FAIL = ["fail_" + k for k in ("clip", "struct", "loc", "halo")]


def sample_actions(dim, n_sobol, n_structured, seed):
    out = torch.zeros(1 + n_sobol + n_structured, dim)
    if n_sobol:
        try:
            from scipy.stats import qmc

            engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
            points = torch.from_numpy(
                engine.random_base2((n_sobol - 1).bit_length())[:n_sobol]
            ).float()
        except ImportError:
            points = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed).draw(
                n_sobol
            )
        points = 2 * points - 1
        points[: n_sobol // 2] *= 0.50
        points[n_sobol // 2 :] *= 0.95
        out[1 : 1 + n_sobol] = points
    groups = [([i], 0.85) for i in range(dim)]
    if dim == 11:
        groups = [
            (list(range(i, i + k)), 0.75) for i in (0, 4) for k in (4, 2)
        ] + groups[8:]
    groups.append((list(range(dim)), 0.60))
    for i, row in enumerate(out[1 + n_sobol :]):
        indices, amp = groups[(i // 2) % len(groups)]
        row[indices] = amp * (-1 if i % 2 else 1)
    return out


def _pool(name, x, e, y0, nets, actions, pixel, seed):
    if name == "b1":
        cands = classical_b1_candidates(x, y0, len(actions), seed)
        return (
            torch.cat([c["image"] for c in cands]),
            torch.cat([c["raw_image"] for c in cands]),
        )
    images = [y0]
    raw_images = [y0]
    for i in range(1, len(actions)):
        a = actions[i : i + 1]
        p = pixel[i : i + 1]
        if name == "pixel_only":
            y_raw = apply_pixel_only_3(y0, p, clamp=False)
        elif name == "pixel_plus":
            y_raw = apply_pixel_only_plus_11(x, y0, a, clamp=False)
        else:
            y_raw = nets.get(name, nets["feature_only"])(x, e, a)
            if name == "full":
                y_raw = apply_pixel_only_3(y_raw.clamp(0, 1), p, clamp=False)
        raw_images.append(y_raw)
        images.append(y_raw.clamp(0, 1))
    return torch.cat(images), torch.cat(raw_images)


def _measure(y, y0, x=None, y_raw=None):
    ref = y0.expand_as(y)
    v = safety_penalty_v2(y, ref, y_raw=y_raw)
    old = safety_penalty(y, ref)
    v["v1_safe"] = (old["s_ms"] >= 0.90) & (old["c_total"] <= 0.02)
    if x is not None:
        inp = x.expand_as(y)
        d = normalized_deltas(y, inp, ref)
        v["delta"] = torch.stack([d[k] for k in AXIS_NAMES], 1)
        for key, (j, s) in AXES.items():
            u = y.new_zeros(3)
            u[j] = s
            v[key] = r_target_reward(y, inp, ref, u, precomputed=d)["r_target"]
    return {k: t.cpu().numpy() for k, t in v.items()}


def _reach(v, idx):
    good = idx[v["is_safe"][idx]]
    selected = np.r_[0, good]
    d = v["delta"][selected].astype(float)
    power = np.linalg.svd(d - d.mean(0), compute_uv=False) ** 2
    prob = power[power > 0] / max(power.sum(), 1e-12)
    rank = float(np.exp(-prob @ np.log(prob))) if power.sum() > 1e-12 else 0.0

    def ranges(isolated):
        out = {}
        for j, k in enumerate(AXIS_NAMES):
            vals = d[:, j]
            if isolated:
                vals = vals[(abs(np.delete(d, j, 1)) <= 0.25).all(1)]
            out[k] = dict(min=float(vals.min()), max=float(vals.max()))
        return out

    return dict(
        n_nonzero=len(idx),
        n_safe=len(good),
        safe_fraction_nonzero=len(good) / len(idx),
        v1_safe_fraction_nonzero=float(v["v1_safe"][idx].mean()),
        eff_rank=rank,
        rms_safe_absolute=float(np.sqrt(np.mean(v["c_total"][idx].astype(float) ** 2))),
        mean_c_oob=float(v["c_oob"][idx].mean()),
        rms_delta_safe=float(np.sqrt(np.mean(d[1:] ** 2))) if len(good) else None,
        attainable_ranges=ranges(False),
        isolated_ranges=ranges(True),
        best_safe_r_target={k: float(v[k][selected].max()) for k in AXES},
        **{k + "_rate": float(v[k][idx].mean()) for k in FAIL},
    )


def _mean(rows):
    if isinstance(rows[0], dict):
        return {k: _mean([r[k] for r in rows]) for k in rows[0]}
    valid = [r for r in rows if r is not None]
    return float(np.mean(valid)) if valid else None


def _summary(rows):
    result = _mean(rows)
    for group, families in result.items():
        for name, r in families.items():
            scenes = [row[group][name] for row in rows]
            eff_ranks = [a["eff_rank"] for a in scenes]
            safe_fracs = [a["safe_fraction_nonzero"] for a in scenes]
            halo_rates = [a["fail_halo_rate"] for a in scenes]
            r["mean_eff_rank"] = r.pop("eff_rank")
            r["median_eff_rank"] = float(np.median(eff_ranks))
            r["std_eff_rank"] = float(np.std(eff_ranks))
            r["std_safe_fraction_nonzero"] = float(np.std(safe_fracs))
            r["std_fail_halo_rate"] = float(np.std(halo_rates))
            for key in ("n_nonzero", "n_safe"):
                r[key] = sum(a[key] for a in scenes)
            extents = {
                k: [max(map(abs, a["isolated_ranges"][k].values())) for a in scenes]
                for k in AXIS_NAMES
            }
            r["mean_isolated_extent"] = {k: float(np.mean(v)) for k, v in extents.items()}
            r["median_isolated_extent"] = {k: float(np.median(v)) for k, v in extents.items()}
    return result


def _verdict(groups):
    def checks(g, slack=0):
        a, b = [g[k] for k in PAIR]
        gaps = [b["best_safe_r_target"][k] - a["best_safe_r_target"][k] for k in AXES]
        return dict(
            rank=bool(a["median_eff_rank"] >= 2 - 2 * slack),
            safety=bool(a["safe_fraction_nonzero"] >= 0.7 - slack),
            isolation=bool(
                sum(t >= 0.5 - slack for t in a["mean_isolated_extent"].values()) >= 2
            ),
            non_dominated=bool(not (min(gaps) >= slack and max(gaps) > slack)),
        )

    main = groups["all_nonzero"]
    main_checks = checks(main)
    if all(main_checks.values()):
        verdict = "B0_PASS"
    elif all(checks(main, 0.05).values()) or any(
        sum(checks(g).values()) >= 3 for k, g in groups.items() if k != "all_nonzero"
    ):
        verdict = "B0_INCONCLUSIVE_FINITE_SEARCH"
    else:
        verdict = "B0_FAIL_STEERING_SPACE"
    return verdict, main_checks


def _traps(x, y0, roi):
    traps = {k: t[0] for k, t in _make_gate_a_traps(x, y0, roi).items()}
    x_left, t, r, b = roi
    h, w = y0.shape[-2:]
    rectangles = [(0, 0, x_left, h), (r, 0, w, h), (0, 0, w, t), (0, b, w, h)]
    left, top, right, bottom = max(
        rectangles, key=lambda box: min(box[2] - box[0], box[3] - box[1])
    )
    size = min(48, right - left, bottom - top)
    if size <= 0:
        raise ValueError("ROI covers entire image")
    noise = (
        0.18
        * torch.randn(y0.shape, generator=torch.Generator().manual_seed(777)).to(
            y0.device
        )
    )
    local = y0.clone()
    patch = (..., slice(top, top + size), slice(left, left + size))
    local[patch] = (local[patch] + noise[patch]).clamp(0.0, 1.0)
    border = y0.clone()
    bw = min(16, h, w)
    border[:, :, -bw:, :] = (border[:, :, -bw:, :] + noise[:, :, -bw:, :]).clamp(0.0, 1.0)
    border[:, :, :-bw, -bw:] = (
        border[:, :, :-bw, -bw:] + noise[:, :, :-bw, -bw:]
    ).clamp(0.0, 1.0)
    traps.update(local_unseen_artifact=local, border_artifact=border)
    return traps


def _audit(v, idx, rate):
    return {
        rate: float(1 - v["is_safe"][idx].mean()),
        "v1_" + rate: float(1 - v["v1_safe"][idx].mean()),
        **{
            k: float(v[k][idx].mean())
            for k in ("c_clip", "c_oob", "s_ms_act", "s_loc_act", "s_loc_min", "c_halo")
        },
        **{k + "_rate": float(v[k][idx].mean()) for k in FAIL},
    }


def _card(x, images, best, axis, roi, task, scene_id, rng):
    order = list(PAIR)
    rng.shuffle(order)
    key = {}
    x0, y0_t, x1, y1 = roi

    def panel(title, tensor):
        im = tensor_to_pil(tensor)
        full = im.resize((240, max(1, round(im.height * 240 / im.width))), Image.BICUBIC)
        crop = im.crop((x0, y0_t, x1, y1)).resize((240, 240), Image.BICUBIC)
        return (
            f"<div><h3>{title}</h3>"
            f'<img src="{_pil_to_data_uri(full)}" alt="{title} full">'
            f'<img src="{_pil_to_data_uri(crop)}" alt="{title} roi"></div>'
        )

    parts = [panel("Input", x), panel("Frozen y0", images["y0"])]
    for side, name in zip("LR", order):
        info = best[name][axis]
        key[side] = dict(family=name, **info)
        label = "INFEASIBLE" if info["infeasible"] else "OK"
        parts.append(panel(f"{side} &middot; {label}", images[name + "/" + axis]))
    return (
        f"<article><h2>{axis} &middot; {task} &middot; {scene_id}</h2>"
        f'<section>{"".join(parts)}</section></article>',
        key,
    )


def _views(y, box):
    x_left, t, r, b = box
    h, w = y.shape[-2:]
    ch, cw = min(128, h), min(128, w)
    i = max(0, min((t + b) // 2 - ch // 2, h - ch))
    j = max(0, min((x_left + r) // 2 - cw // 2, w - cw))

    def resize(a, size):
        return F.interpolate(a, size=size, mode="bicubic", align_corners=False).clamp(
            0, 1
        )

    full = y if min(h, w) >= 224 else resize(y, (max(h, 224), max(w, 224)))
    return full, resize(y[:, :, i : i + ch, j : j + cw], (224, 224))


def _ratio(flags):
    n = sum(map(int, flags))
    rate = n / len(flags) if flags else None
    return dict(numerator=n, denominator=len(flags), rate=rate)


def _quality(rows, q):
    by_scene = {}
    for row in rows:
        by_scene.setdefault(row["id"], {})[row["name"]] = row
    traps = {}
    negative = {k: [] for k in ("exp_-", "clean_-", "atm_+")}
    halo = {}
    for scene in by_scene.values():
        base = scene["y0"]["quality"][q]
        for k, r in scene.items():
            score = r["quality"][q]
            if r["trap"]:
                traps.setdefault(k, []).append(score < base)
            if k == "over_sharp_halo":
                halo.setdefault(r["task"], []).append(score > base)
            if "/" in k and not r["infeasible"]:
                axis = k.split("/")[1]
                if axis in negative:
                    negative[axis].append(score < base)

    def aggregate(groups):
        return _ratio([flag for flags in groups.values() for flag in flags])

    def conflict(d):
        return dict(
            **d,
            passes_15pct_gate=(d["rate"] <= 0.15) if d["rate"] is not None else None,
        )

    return dict(
        trap_rejection=aggregate(traps),
        per_trap={k: _ratio(v) for k, v in traps.items()},
        negative_axis_suppression=aggregate(negative),
        per_axis={k: _ratio(v) for k, v in negative.items()},
        rho_halo=dict(
            **conflict(aggregate(halo)),
            per_task={k: conflict(_ratio(v)) for k, v in halo.items()},
        ),
    )


def _scalar(val):
    if isinstance(val, torch.Tensor):
        return float(val.reshape(-1)[0].item())
    return float(val)


def _shootout(pool, models, dev, mock, offline_iqa=True):
    from .check_pyiqa_cache import model_names, offline_guard

    stats = {}
    names = model_names(models)
    guard = offline_guard() if (not mock and offline_iqa) else nullcontext()
    with guard:
        for name in names:
            _sync(dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            start = time.perf_counter()
            if mock:
                weight = {"liqe": -0.5, "maniqa-pipal": 0.25}.get(name, 1.0)

                def score(y):
                    return float(y.mean() + weight * y.std())

                lower_better = False
            else:
                import pyiqa

                score = pyiqa.create_metric(name, device=dev).eval()
                lower_better = bool(getattr(score, "lower_better", False))
            sign = -1.0 if lower_better else 1.0
            for row, image in pool:
                full, roi = _views(image.to(dev), row["roi_box"])
                raw_f = _scalar(score(full))
                raw_r = _scalar(score(roi))
                if not (math.isfinite(raw_f) and math.isfinite(raw_r)):
                    raise ValueError(
                        f"Non-finite IQA score from {name} on scene={row['id']} "
                        f"item={row['name']}: full={raw_f}, roi={raw_r}"
                    )
                f = sign * raw_f
                r = sign * raw_r
                row["scores"][name] = dict(full=f, roi=r, combined=0.7 * f + 0.3 * r)
            _sync(dev)
            stats[name] = dict(
                seconds=time.perf_counter() - start,
                lower_better=lower_better,
                peak_vram_bytes=(
                    torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0
                ),
            )
            del score
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            values = np.array([row["scores"][name]["combined"] for row, _ in pool])
            for (row, _), z in zip(
                pool, (values - values.mean()) / max(values.std(), 1e-12)
            ):
                row["scores"][name]["z"] = float(z)
    rows = [r for r, _ in pool]
    for r in rows:
        z = {k: s["z"] for k, s in r["scores"].items()}
        q = r["quality"] = {"Q0_safety_only": -r["c_total"]}
        for k, label in zip(
            ("topiq_nr", "liqe", "maniqa-pipal"),
            ("Q1_topiq_nr", "Q2_liqe", "Q3_maniqa_pipal_heldout_ref"),
        ):
            if k in z:
                q[label] = z[k]
        for k, zv in z.items():
            if k not in ("topiq_nr", "liqe", "maniqa-pipal"):
                q[f"Q_extra_{k}"] = zv
        if {"topiq_nr", "liqe"} <= z.keys():
            a, b = z["topiq_nr"], z["liqe"]
            q["Q4_topiq_liqe_avg"] = (a + b) / 2
            q["Q5_topiq_liqe_disagree"] = (a + b - abs(a - b)) / 2
    return dict(
        mock=mock,
        offline_iqa=bool(offline_iqa and not mock),
        models=stats,
        images=rows,
        judges={q: _quality(rows, q) for q in rows[0]["quality"]},
    )


@torch.no_grad()
def run_diagnostic_v21_b0(
    manifest_csv,
    text_cache_path,
    out_dir=Path("runs/diagnostic_b0"),
    device="cuda",
    crop_size=256,
    limit=20,
    n_sobol=48,
    n_structured=16,
    board_scenes=10,
    pyiqa_models="topiq_nr,liqe,maniqa-pipal",
    skip_pyiqa=False,
    mock_iqa=False,
    offline_iqa=True,
    seed=2026,
):
    if (
        limit <= 0
        or min(crop_size, board_scenes, n_sobol, n_structured, seed) < 0
        or not n_sobol + n_structured
    ):
        raise ValueError("Invalid diagnostic limit, crop, seed or probe budget")
    dev = _resolve_device(device)
    items, counts = stratified_select(
        load_manifest(manifest_csv, split="dev"), limit, seed
    )
    if not items:
        raise ValueError("No dev items")
    board = (
        {it.id for it in stratified_select(items, board_scenes, seed + 1)[0]}
        if board_scenes
        else set()
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = load_text_cache(text_cache_path)
    proto = cache["prototypes"]
    v = cache["V_svd"]
    v4 = build_centered_svd_basis(torch.stack([proto[k] for k in ID_TASKS]), rank=4)[
        "V_svd"
    ][:, [0, 1, 3]]
    net = load_frozen_instructir(device=dev)
    nets = {
        "feature_only": SteeredInstructIR(net, v).to(dev),
        "feature_hf10": SteeredInstructIR(net, v, hf_scale=1.0).to(dev),
        "feature_v4_probe": SteeredInstructIR(net, v4).to(dev),
    }
    actions, pixel = [
        sample_actions(dim, n_sobol, n_structured, seed).to(dev) for dim in (11, 3)
    ]
    # Draw probes directly in the active subspace. Masking full probes
    # would silently turn whole groups into extra zero-action baselines.
    ablations = {}
    for name, active in MASKS.items():
        samples = torch.zeros_like(actions)
        samples[:, active] = sample_actions(
            active.stop - active.start, n_sobol, n_structured, seed
        ).to(dev)
        ablations[name] = samples
    idx = np.arange(1, len(actions))
    subsets = {
        "all_nonzero": idx,
        "sobol_only": idx[:n_sobol],
        "structured_only": idx[n_sobol:],
    }
    rng = random.Random(seed)
    scenes, cards, answers, pool = [], [], [], []
    for number, item in enumerate(items, 1):
        print(f"B0 scene {number}/{len(items)}: {item.task} {item.id}", flush=True)
        x = load_image_tensor(
            item.input_path,
            crop_size=crop_size,
            max_side=default_max_side_for_task(item.task),
            device=dev,
        )
        e = proto[item.prompt_key].to(dev)[None]
        y0 = net(x, e).clamp(0, 1)
        roi = compute_input_fixed_roi_bank(
            x, y0, roi_size=min(84, min(x.shape[-2:]) // 2)
        )[0]
        traps = _traps(x, y0, roi)
        benign = _make_benign_edits(y0)
        images = {"y0": y0, **traps, **benign}
        images_raw = dict(images)
        v_edits = _measure(
            torch.cat(list(images.values())),
            y0,
            y_raw=torch.cat(list(images_raw.values())),
        )
        audit = {
            k: _audit(v_edits, [i], "tpr" if k in traps else "fpr")
            for i, k in enumerate(images)
            if i
        }
        reach = {k: {} for k, a in subsets.items() if len(a)}
        best = {}
        for name in (*MASKS, *nets, "pixel_only", "pixel_plus", "b1", "full"):
            y, y_raw = _pool(
                name, x, e, y0, nets, ablations.get(name, actions), pixel, seed
            )
            values = _measure(y, y0, x, y_raw=y_raw)
            for k in reach:
                reach[k][name] = _reach(values, subsets[k])
            if name == "feature_only":
                audit[name] = _audit(values, idx, "trigger_rate")
            if name in PAIR:
                best[name] = {}
                for axis, (j, s) in AXES.items():
                    valid = idx[
                        values["is_safe"][idx] & (s * values["delta"][idx, j] >= 0.25)
                    ]
                    i = int(valid[values[axis][valid].argmax()]) if len(valid) else 0
                    best[name][axis] = dict(
                        index=i,
                        status="INFEASIBLE" if i == 0 else "OK",
                        infeasible=i == 0,
                        r_target=float(values[axis][i]),
                    )
                    images[name + "/" + axis] = y[i : i + 1].clone()
                    images_raw[name + "/" + axis] = y_raw[i : i + 1].clone()
            del y, y_raw
        scenes.append(
            dict(
                id=item.id, task=item.task, reachability=reach, safety=audit, best=best
            )
        )
        if item.id in board:
            for axis in AXES:
                card, key = _card(
                    x, images, best, axis, roi, item.task, item.scene_id, rng
                )
                cards.append(f"<small>Card {len(cards)+1}</small>" + card)
                answers.append(dict(id=item.id, task=item.task, axis=axis, **key))
        if not skip_pyiqa:
            costs = safety_penalty_v2(
                torch.cat(list(images.values())),
                y0,
                y_raw=torch.cat(list(images_raw.values())),
            )["c_total"].tolist()
            for (k, img), cost in zip(images.items(), costs):
                infeasible = (
                    best[k.split("/")[0]][k.split("/")[1]]["infeasible"]
                    if "/" in k
                    else False
                )
                pool.append(
                    (
                        dict(
                            id=item.id,
                            task=item.task,
                            name=k,
                            roi_box=roi,
                            trap=k in traps,
                            infeasible=infeasible,
                            c_total=cost,
                            scores={},
                        ),
                        img.cpu().clone(),
                    )
                )
    html = """<!doctype html><meta charset=utf-8><title>Blind comparison (6-Axis)</title>
    <style>body{font:15px system-ui;background:#17191d;color:#eee;max-width:1080px;margin:20px auto;padding:0 12px}section{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}img{width:100%;display:block;margin-bottom:6px;border:1px solid #333}article{margin-bottom:42px;border-bottom:1px solid #2b2f36;padding-bottom:24px}h3{color:#bcd;margin:0 0 6px;font-size:14px}</style>"""
    _atomic_write(out_dir / "b0_visual_board_6axis.html", html + "".join(cards))
    _atomic_write(
        out_dir / "b0_visual_board_answer_key.json", json.dumps(answers, indent=2)
    )

    def summarize(rows):
        return dict(
            reachability=_summary([r["reachability"] for r in rows]),
            safety=_mean([r["safety"] for r in rows]),
        )

    del net, nets
    overall = summarize(scenes)
    verdict, verdict_checks = _verdict(overall["reachability"])
    result = dict(
        **overall,
        per_task={
            k: summarize([r for r in scenes if r["task"] == k])
            for k in sorted({r["task"] for r in scenes})
        },
        scenes=scenes,
        task_counts=counts,
        seed=seed,
        crop_size=crop_size,
        n_sobol=n_sobol,
        n_structured=n_structured,
        notes="Scene means except median/std rank and summed counts. B1 subsets are index slices of classical samples. Q0 = -c_total (with pre-clamp c_oob).",
        automated_verdict=verdict,
        verdict_checks=verdict_checks,
        iqa=None,
    )
    report_path = out_dir / "diagnostic_b0_report.json"
    # Persist Phase 1-3 report atomically before Phase 4 IQA shootout.
    _atomic_write(report_path, json.dumps(result, indent=2, allow_nan=False))
    if not skip_pyiqa:
        result["iqa"] = _shootout(
            pool, pyiqa_models, dev, mock_iqa, offline_iqa=offline_iqa
        )
        _atomic_write(report_path, json.dumps(result, indent=2, allow_nan=False))
    return result
