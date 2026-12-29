"""3-Minute Real-GPU Pre-Flight Gate (runs on A100/GPU BEFORE full Gate A or Phase 1).

Zero mocks, zero skipped tasks. Hard-fails (exit code 1) if ANY of the 5 tasks
loses LIQE/LoRA gradient, lacks offline IQA weights, gets wiped out by Stage 1
scoring, or fails Q-Insight sanity checks — aborting at minute ~3 instead of
wasting 90 minutes of GPU compute.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import secrets
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn.functional as F

from paretosteer.backbone import load_frozen_instructir
from paretosteer.check_pyiqa_cache import check_cache, offline_guard
from paretosteer.data import default_max_side_for_task, load_image_tensor, load_manifest
from paretosteer.gates import _resolve_device, load_text_cache
from paretosteer.judge_7b import build_7b_judge, make_gate_a_7b_traps
from paretosteer.lora import LoRAInstructIR
from paretosteer.losses import lightweight_liqe_loss
from paretosteer.train_lora import LIGHT_DEFAULTS, LIGHT_TRAIN_DEFAULTS


EXPECTED_TASKS = frozenset({"backlit", "dehazing", "denoising", "deraining", "lol"})


def _order_task_items(task: str, items: list) -> list:
    if task != "denoising":
        return items
    return sorted(items, key=lambda it: "s001_" in it.scene_id)


@torch.no_grad()
def run_gpu_preflight(args: argparse.Namespace) -> int:
    if args.per_task < 1:
        raise ValueError(f"--per-task must be >= 1, got {args.per_task}")
    s1_be = getattr(args, "stage1_backend", "visualquality_r1")
    s2_be = getattr(args, "stage2_backend", "q_insight_cmp")
    if s1_be == "mock" or s2_be == "mock":
        raise ValueError(f"GPU preflight forbids mock judge backend (stage1={s1_be!r}, stage2={s2_be!r})")
    if s1_be not in (None, "", "none") and s1_be == s2_be:
        raise ValueError(
            f"Incompatible scorer configuration: stage1_backend == stage2_backend == {s1_be!r} "
            "(selection bias); use --stage1-backend none"
        )
    t_start = perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dev = _resolve_device(args.train_device)
    dev_items = load_manifest(Path(args.manifest), split="dev")
    protos = load_text_cache(Path(args.cache))["prototypes"]
    base = load_frozen_instructir(train_dev)

    checks: list[tuple[str, str]] = []
    report: dict[str, object] = {"checks": []}

    present_tasks = sorted({item.task for item in dev_items})
    missing_tasks = sorted(EXPECTED_TASKS - set(present_tasks))
    report["present_tasks"] = present_tasks
    report["missing_tasks"] = missing_tasks
    if not present_tasks:
        checks.append(("FAIL", "G0 Dev manifest contains zero items"))
    elif missing_tasks and not getattr(args, "allow_partial_tasks", False):
        checks.append(("FAIL", f"G0 Dev manifest missing expected tasks: {missing_tasks} (present={present_tasks})"))
    else:
        checks.append(("PASS", f"G0 Dev manifest tasks verified: {present_tasks}"))

    # ------------------------------------------------------------------
    # GATE G1: Offline IQA cache + real autograd LIQE & LoRA probe (BASE_PYTHON)
    # ------------------------------------------------------------------
    if args.stage in ("all", "liqe"):
        cache_ok = False
        try:
            cache_res = check_cache(args.iqa_models, str(train_dev), offline=True)
            report["iqa_cache"] = cache_res
            cache_ok = True
            checks.append(("PASS", f"G1a Offline IQA cache verified: {sorted(cache_res['scores'])}"))
        except Exception as exc:
            report["iqa_cache_error"] = f"{type(exc).__name__}: {exc}"
            checks.append(("FAIL", f"G1a Offline IQA cache missing/broken ({args.iqa_models}): {type(exc).__name__}: {exc}"))

        if cache_ok:
            with offline_guard():
                import pyiqa
                raw_liqe = pyiqa.create_metric("liqe", as_loss=True, device=train_dev).eval().requires_grad_(False)

            def liqe_metric(t: torch.Tensor) -> torch.Tensor:
                h, w = t.shape[-2:]
                if min(h, w) < 224:
                    t = F.interpolate(t, (max(h, 224), max(w, 224)), mode="bicubic", align_corners=False).clamp(0, 1)
                return raw_liqe(t)

            liqe_by_task: dict[str, list[float]] = defaultdict(list)
            active_by_task: dict[str, list[float]] = defaultdict(list)
            probe_by_task: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

            for item in dev_items:
                x = load_image_tensor(item.input_path, args.crop, default_max_side_for_task(item.task), train_dev)
                proto = protos[item.prompt_key].reshape(1, -1).to(train_dev)
                y0 = base(x, proto).clamp(0, 1)
                q0 = float(liqe_metric(y0).item())
                with torch.enable_grad():
                    y = y0.detach().clone().requires_grad_(True)
                    loss_d = lightweight_liqe_loss(y, y0, liqe_metric, liqe_y0=q0)
                    g = torch.autograd.grad(loss_d["l_lift"], y, allow_unused=True)[0] if loss_d["l_lift"].requires_grad else None
                    has_grad = 1.0 if (g is not None and bool(g.isfinite().all().item()) and float(g.abs().max().item()) > 1e-7) else 0.0
                liqe_by_task[item.task].append(q0)
                active_by_task[item.task].append(has_grad)
                if item.task not in probe_by_task and not (item.task == "denoising" and "s001_" in item.scene_id):
                    probe_by_task[item.task] = (x.cpu(), proto.cpu(), y0.cpu())
            for item in dev_items:
                if item.task not in probe_by_task:
                    x = load_image_tensor(item.input_path, args.crop, default_max_side_for_task(item.task), train_dev)
                    proto = protos[item.prompt_key].reshape(1, -1).to(train_dev)
                    probe_by_task[item.task] = (x.cpu(), proto.cpu(), base(x, proto).clamp(0, 1).cpu())

            liqe_summary = {}
            dead_tasks = []
            for task in sorted(liqe_by_task):
                qs = np.array(liqe_by_task[task])
                act = float(np.mean(active_by_task[task]))
                liqe_summary[task] = dict(
                    n=len(qs), active_grad_rate=act,
                    min=float(qs.min()), p25=float(np.percentile(qs, 25)), med=float(np.median(qs)), max=float(qs.max()),
                )
                print(f"[G1 LIQE] {task:10s}: grad_active={act:5.1%} | q0 min/med/max={qs.min():.2f}/{np.median(qs):.2f}/{qs.max():.2f}")
                if act < args.min_liqe_active:
                    dead_tasks.append(f"{task}={act:.1%}")
            report["liqe_scan"] = liqe_summary
            if not liqe_summary or dead_tasks:
                checks.append(("FAIL", f"G1b Real-autograd LIQE gradient dead on tasks: {', '.join(dead_tasks) or 'none'} (<{args.min_liqe_active:.0%})"))
            else:
                checks.append(("PASS", f"G1b All {len(liqe_summary)} tasks have >= {args.min_liqe_active:.0%} real-autograd LIQE gradient"))

            # Real LoRA forward+backward step for each (objective, task) independently
            probe_tasks = sorted(probe_by_task)
            lora_model = LoRAInstructIR(base, rank=8, alpha=8.0, use_checkpoint=True).train()
            params = lora_model.trainable_parameters()
            lora_probe = {}
            bad_lora = []
            for obj, (d_lift, d_drop, d_band) in LIGHT_DEFAULTS.items():
                d_ref, d_safe, _, _ = LIGHT_TRAIN_DEFAULTS[obj]
                per_task_probe = {}
                for task in probe_tasks:
                    x_s, proto_s, y0_s = probe_by_task[task]
                    lora_model.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        raw = lora_model(x_s.to(train_dev), proto_s.to(train_dev))
                        y = raw.clamp(0, 1)
                        loss_d = lightweight_liqe_loss(
                            y, y0_s.to(train_dev), liqe_metric if d_lift or d_drop else None, y_raw=raw, objective=obj,
                            lambda_ref=d_ref, lambda_safe=d_safe,
                            lambda_lift=d_lift, lambda_drop=d_drop, drop_deadband=d_band,
                        )
                        if loss_d["loss"].requires_grad:
                            loss_d["loss"].backward()
                    grads = [p.grad for p in params if p.grad is not None]
                    finite = bool(grads) and all(bool(g.isfinite().all().item()) for g in grads)
                    gnorm = float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads])).item()) if finite else None
                    if gnorm is not None and not math.isfinite(gnorm):
                        finite, gnorm = False, None
                    per_task_probe[task] = dict(finite=finite, grad_norm=gnorm)
                    norm_str = f"{gnorm:.6f}" if gnorm is not None else "None"
                    print(f"[G1 LoRA] {obj:10s} {task:10s}: finite={finite} grad_norm={norm_str}")
                    if not finite or gnorm is None or gnorm <= 1e-7:
                        bad_lora.append(f"{obj}/{task}(finite={finite},norm={norm_str})")
                lora_probe[obj] = per_task_probe
            report["lora_grad_probe"] = lora_probe
            if not probe_tasks or bad_lora:
                checks.append(("FAIL", f"G1c Real LoRA backward probe failed: {', '.join(bad_lora) or 'no tasks'}"))
            else:
                checks.append(("PASS", f"G1c Real LoRA backward probe finite & nonzero for all {len(lora_probe)} objectives x {len(probe_tasks)} tasks"))

            del lora_model, raw_liqe
            gc.collect()
            if train_dev.type == "cuda":
                torch.cuda.empty_cache()

    if args.stage in ("all", "vlm"):
        required_tasks = set(present_tasks) if getattr(args, "allow_partial_tasks", False) else set(EXPECTED_TASKS)
        judge_dev = _resolve_device(args.judge_device)
        by_task_items: dict[str, list] = defaultdict(list)
        for item in dev_items:
            by_task_items[item.task].append(item)
        smoke_items_by_task: dict[str, list[tuple[object, torch.Tensor, torch.Tensor]]] = defaultdict(list)
        for task, items in sorted(by_task_items.items()):
            for item in _order_task_items(task, items)[: args.per_task]:
                x = load_image_tensor(item.input_path, args.crop, default_max_side_for_task(item.task), train_dev)
                proto = protos[item.prompt_key].reshape(1, -1).to(train_dev)
                y0 = base(x, proto).clamp(0, 1)
                smoke_items_by_task[task].append((item, x.cpu(), y0.cpu()))

        del base
        gc.collect()
        if train_dev.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # GATE G2: Real Stage-1 VLM probe (skipped cleanly when --stage1-backend none)
        # ------------------------------------------------------------------
        if args.stage1_backend in (None, "", "none"):
            report["stage1_probe"] = dict(skipped=True, backend="none")
            checks.append(("PASS", "G2 Stage-1 disabled (--stage1-backend none)"))
        else:
            s1_judge = build_7b_judge(args.stage1_backend, args.stage1_model, device=str(judge_dev), offline=True, max_new_tokens=args.max_new_tokens)
            s1_ok_by_task = Counter()
            s1_tot_by_task = Counter()
            s1_trunc = 0
            s1_samples = []
            for task, entries in sorted(smoke_items_by_task.items()):
                for item, _x, y0 in entries:
                    val, ok, raw, ms, trunc = s1_judge._score_ex(y0)
                    s1_tot_by_task[task] += 1
                    s1_trunc += int(trunc)
                    if ok and val is not None:
                        s1_ok_by_task[task] += 1
                    s1_samples.append(dict(task=task, scene_id=item.scene_id, score=val, ok=ok, trunc=trunc, ms=round(ms, 1), raw_tail=raw[-140:]))
                    print(f"[G2 {args.stage1_backend}] {task:10s} {item.scene_id}: ok={ok} score={val} trunc={trunc} ({ms:.0f}ms)")

            report["stage1_probe"] = dict(
                backend=args.stage1_backend, model=args.stage1_model,
                ok_by_task=dict(s1_ok_by_task), tot_by_task=dict(s1_tot_by_task),
                truncations=s1_trunc, samples=s1_samples,
            )
            missing_s1 = sorted(required_tasks - set(s1_tot_by_task))
            bad_s1 = [f"{t}={s1_ok_by_task[t]}/{s1_tot_by_task[t]}" for t in sorted(s1_tot_by_task) if s1_ok_by_task[t] < s1_tot_by_task[t]]
            if not s1_tot_by_task or missing_s1 or bad_s1 or s1_trunc > 0:
                checks.append(("FAIL", f"G2 Stage-1 ({args.stage1_backend}) failures: missing_tasks={missing_s1}, bad={bad_s1}, trunc={s1_trunc}"))
            else:
                checks.append(("PASS", f"G2 Stage-1 ({args.stage1_backend}) parsed 100% across all {len(s1_tot_by_task)} tasks (0 truncations)"))

            del s1_judge
            gc.collect()
            if judge_dev.type == "cuda":
                torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # GATE G3: Real Stage-2 sanity & trap probe (1 scene/task x 3 key traps)
        # ------------------------------------------------------------------
        s2_judge = build_7b_judge(
            args.stage2_backend, args.stage2_model, args.stage2_subfolder,
            device=str(judge_dev), offline=True, max_new_tokens=args.max_new_tokens,
            use_ref=args.stage2_use_ref, allow_tie=args.stage2_allow_tie, roi_zoom=args.stage2_roi_zoom,
        )
        key_traps = ("waxy_over_smooth", "over_sharp_halo", "color_bleach")
        order_rng = secrets.SystemRandom()
        cm = Counter()
        task_wins, task_tot = Counter(), Counter()
        parse_ok_n = trunc_n = y0_wins = total_duels = 0
        s2_samples, repeat_probes = [], []
        for task, entries in sorted(smoke_items_by_task.items()):
            item, x, y0 = entries[0]
            roi = (0, 0, y0.shape[-1] // 2, y0.shape[-2] // 2)
            traps = make_gate_a_7b_traps(x, y0, roi)
            trap_order = list(key_traps)
            order_rng.shuffle(trap_order)
            for tname in trap_order:
                flip = order_rng.random() < 0.5
                v = s2_judge.compare_pair(y0, traps[tname], x, item.task, flip_first=flip)
                total_duels += 1
                task_tot[task] += 1
                parse_ok_n += int(v.parse_ok)
                trunc_n += int(v.truncated_fwd or v.truncated_rev)
                y0_wins += int(v.verdict == 1)
                task_wins[task] += int(v.verdict == 1)
                cm[f"({v.fwd_choice},{v.rev_choice})"] += 1
                if v.parse_ok and v.swap_consistent and v.verdict == 1 and len(repeat_probes) < 4:
                    repeat_probes.append((y0, traps[tname], x, item.task, flip, v))
                if len(s2_samples) < 5:
                    s2_samples.append(dict(
                        task=task, scene_id=item.scene_id, trap=tname, verdict=v.verdict,
                        fwd=v.fwd_choice, rev=v.rev_choice, ms=round(v.latency_ms, 1),
                        raw_fwd_tail=v.raw_fwd[-140:], raw_rev_tail=v.raw_rev[-140:],
                    ))
                print(f"[G3 {args.stage2_backend}] {task:10s} {item.scene_id} {tname:18s}: verdict={v.verdict:+d} (fwd={v.fwd_choice:+d},rev={v.rev_choice:+d}) ok={v.parse_ok} ({v.latency_ms:.0f}ms)")

        repeat_ok = 0
        for y0_r, tr_r, x_r, task_r, orig_flip, v1 in repeat_probes:
            v2 = s2_judge.compare_pair(y0_r, tr_r, x_r, task_r, flip_first=not orig_flip)
            trunc_n += int(v2.truncated_fwd or v2.truncated_rev)
            same = v2.parse_ok and v2.swap_consistent and v2.verdict == v1.verdict and not (v2.truncated_fwd or v2.truncated_rev)
            if s2_judge.single:
                same = (
                    same and v2.score_a is not None and v2.score_b is not None
                    and v1.score_a is not None and v1.score_b is not None
                    and abs(v2.score_a - v1.score_a) <= s2_judge.score_tie_eps
                    and abs(v2.score_b - v1.score_b) <= s2_judge.score_tie_eps
                )
            repeat_ok += int(same)
        repeat_checked = len(repeat_probes)
        repeat_consistency = repeat_ok / repeat_checked if repeat_checked else 0.0

        parse_rate = parse_ok_n / max(total_duels, 1)
        double_tie = cm.get("(0,0)", 0) / max(total_duels, 1)
        y0_win_rate = y0_wins / max(total_duels, 1)
        per_task_catch = {t: f"{task_wins[t]}/{task_tot[t]}" for t in sorted(task_tot)}
        missing_s2 = sorted(required_tasks - set(task_tot))
        zero_tasks = [t for t in sorted(task_tot) if task_wins[t] == 0]
        report["stage2_probe"] = dict(
            backend=args.stage2_backend, model=args.stage2_model,
            subfolder=getattr(s2_judge, "subfolder", args.stage2_subfolder),
            use_ref=args.stage2_use_ref, allow_tie=args.stage2_allow_tie, roi_zoom=args.stage2_roi_zoom,
            total_duels=total_duels, parse_rate=parse_rate, truncations=trunc_n,
            double_tie_rate=double_tie, y0_trap_catch_rate=y0_win_rate,
            repeat_checked=repeat_checked, repeat_consistency=repeat_consistency,
            per_task_trap_catch=per_task_catch, missing_tasks=missing_s2, zero_catch_tasks=zero_tasks,
            confusion_matrix=dict(cm), samples=s2_samples,
        )
        if missing_s2 or parse_rate < 0.99 or trunc_n > 0:
            checks.append(("FAIL", f"G3 {args.stage2_backend} format/coverage failure: missing_tasks={missing_s2}, parse_rate={parse_rate:.1%}, trunc={trunc_n}"))
        elif repeat_checked == 0 or repeat_consistency < 1.0:
            checks.append(("FAIL", f"G3 {args.stage2_backend} order-invariance repeat probe failed: {repeat_ok}/{repeat_checked} ({repeat_consistency:.1%})"))
        elif zero_tasks or y0_win_rate < args.min_trap_catch:
            checks.append(("FAIL", f"G3 {args.stage2_backend} trap catch failed: pooled={y0_wins}/{total_duels} ({y0_win_rate:.1%}), zero_tasks={zero_tasks}, per_task={per_task_catch}, cm={dict(cm)}"))
        else:
            checks.append(("PASS", f"G3 {args.stage2_backend} smoke healthy: parse={parse_rate:.1%}, repeat={repeat_ok}/{repeat_checked}, trap_catch={y0_wins}/{total_duels} ({y0_win_rate:.1%}), per_task={per_task_catch}, cm={dict(cm)}"))

    fails = [m for s, m in checks if s == "FAIL"]
    verdict = "PREFLIGHT_GPU_PASS" if not fails else "PREFLIGHT_GPU_FAIL"
    report["stage"] = args.stage
    report["verdict"] = verdict
    report["elapsed_s"] = round(perf_counter() - t_start, 2)
    report["checks"] = [dict(status=s, message=m) for s, m in checks]
    (out_dir / f"preflight_gpu_{args.stage}_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8",
    )

    print(f"\n=== GPU PRE-FLIGHT VERDICT: {verdict} ({report['elapsed_s']}s) ===")
    for s, m in checks:
        print(f"[{s:4s}] {m}")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="3-minute fail-closed real-GPU pre-flight gate")
    ap.add_argument("--manifest", default="data/dev_manifest.csv")
    ap.add_argument("--cache", default="runs/text_v2.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-device", default="cuda:0")
    ap.add_argument("--judge-device", default="auto")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--iqa-models", default="liqe,maniqa-pipal,musiq,topiq_nr")
    ap.add_argument("--stage1-backend", choices=("none", "visualquality_r1", "mock"), default="visualquality_r1")
    ap.add_argument("--stage1-model", default="TianheWu/VisualQuality-R1-7B")
    ap.add_argument("--stage2-backend", choices=("q_insight_cmp", "visualquality_r1", "qwen25_vl_7b", "mock"), default="q_insight_cmp")
    ap.add_argument("--stage2-model", default="ByteDance/Q-Insight")
    ap.add_argument("--stage2-subfolder", default=None)
    ap.add_argument("--no-stage2-ref", dest="stage2_use_ref", action="store_false")
    ap.add_argument("--stage2-allow-tie", action="store_true")
    ap.add_argument("--stage2-roi-zoom", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--stage", choices=("all", "liqe", "vlm"), default="all")
    ap.add_argument("--min-liqe-active", type=float, default=0.80)
    ap.add_argument("--min-trap-catch", type=float, default=0.50)
    ap.add_argument("--allow-partial-tasks", action="store_true")
    return run_gpu_preflight(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
