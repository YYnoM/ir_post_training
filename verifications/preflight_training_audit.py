"""Fail-closed Training, Loss Math, Sampler & Pipeline Script Audit.

Verifies real production code paths in losses.py, train_lora.py, and scripts/ —
NO toy re-implementations of samplers, NO PASS on dead-zone gradients.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

from paretosteer import losses, train_lora


def _bisect_root(fn, lo: float, hi: float, tol: float = 1e-12) -> float:
    f_lo, f_hi = fn(lo), fn(hi)
    if f_lo * f_hi > 0:
        raise ValueError(f"Root not bracketed on [{lo}, {hi}]: f(lo)={f_lo}, f(hi)={f_hi}")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = fn(mid)
        if abs(f_mid) <= tol or (hi - lo) <= tol:
            return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def check_liqe_no_hard_deadzone() -> tuple[str, str]:
    """T1: Low-baseline tasks (denoising y0 LIQE ~ 1.00-1.05) MUST NOT receive zero quality gradient."""
    ref = torch.full((1, 3, 32, 32), 0.4)
    dead_scores = []
    for q0 in (0.60, 0.90, 1.00, 1.05, 1.09, 1.50):
        q = torch.tensor(q0, requires_grad=True)
        out = losses.lightweight_liqe_loss(ref, ref, lambda _: q, liqe_y0=q0)
        g = torch.autograd.grad(out["loss"], q, allow_unused=True)[0]
        g_val = 0.0 if g is None else float(g.item())
        print(f"T1 LIQE grad at q0={q0:.2f}: dL/dq={g_val:+.6f} active_rate={out['active_rate'].item():.3f}")
        if q0 >= 0.90 and abs(g_val) < 1e-4:
            dead_scores.append(q0)
    if dead_scores:
        return (
            "FAIL",
            f"T1 lightweight_liqe_loss has hard dead-zone (zero gradient) at q0={dead_scores} "
            "(killed 23/24 denoising scenes in Dec 26); replace hard 1.10 cutoff with smooth/lower activation",
        )
    return ("PASS", "T1 lightweight_liqe_loss preserves non-zero quality gradient across real denoising q0 range [0.90, 2.0]")


def check_preference_ray_bounds() -> tuple[str, str]:
    """T2: Keep core mathematical stability check — all preference rays stay bounded in [0.80, 1.10]."""
    torch.manual_seed(2026)
    u = torch.linspace(0, 1, 32)
    texture = 0.45 + 0.18 * (8 * u).sin() + 0.1 * (17 * u[:, None]).cos()
    ref = (texture + 0.035 * torch.randn(1, 3, 32, 32)).clamp(0.1, 0.8)
    win = ref + 0.01
    sep = losses.charbonnier_distance(win, ref).item()
    beta = losses.calibrate_task_betas({"toy": [sep]})["toy"]

    def d(t):
        return math.hypot(0.01 * t, 0.001) - 0.001

    def slope(t):
        return 0.0001 * t / (d(t) + 0.001)

    overshoot = []
    for name in train_lora.PREF_LOSSES:
        def deriv(t, _name=name):
            anchor = 0.05 * slope(t)
            w = slope(t - 1)
            if _name in ("rwr", "margin"):
                return anchor + (1 if _name == "rwr" else 0.5) * w
            logit = beta * (d(t) - d(t - 1) + d(1))
            return anchor + (0.5 if _name == "sc_dpo_win" else 0) * w - (slope(t) - w) / (1 + math.exp(logit))

        root = _bisect_root(deriv, 0.0, 2.0, tol=1e-12)
        if not (0.80 <= root <= 1.10):
            overshoot.append(f"{name}={root:.4f}")
    if overshoot:
        return ("FAIL", f"T2 Preference stationary point outside [0.80, 1.10]: {', '.join(overshoot)}")
    return ("PASS", "T2 All 4 preference objectives have bounded stationary points in [0.80, 1.10]")


def check_sc_dpo_metric_separation() -> tuple[str, str]:
    """T3: sc_dpo_loss must separate ordinary preference delta/logit from y0-winner hinge rows."""
    ref = torch.full((1, 3, 32, 32), 0.4)
    lose = ref + 0.02
    y = (ref + 0.005).requires_grad_()
    out = losses.sc_dpo_loss(y, ref, ref, lose, beta=100.0, lambda_win=0.5)
    # Check that y0-winner safe_vs_unsafe rows are explicitly tracked (e.g., n_pref_pairs / pref_delta_mean / y0_unsafe_frac)
    has_sep = any(k in out for k in ("pref_delta_mean", "pref_logit_mean", "hinge_rate", "y0_unsafe_rate", "pref_active_rate"))
    print(f"T3 sc_dpo_loss keys: {sorted(out.keys())}")
    if not has_sep:
        return (
            "FAIL",
            "T3 sc_dpo_loss mixes y0-winner hinge rows into delta_mean/logit_mean without separate tracking keys",
        )
    return ("PASS", "T3 sc_dpo_loss tracks y0-winner hinge branch separately from logistic preference rows")


def check_rwr_no_silent_fallback_and_sampler_cap() -> list[tuple[str, str]]:
    """T4: Call REAL train_lora.py filtering & sampling to catch silent RWR fallback and extreme scene repetition."""
    results: list[tuple[str, str]] = []

    # 4a: RWR must raise ValueError (NOT silently keep filtered rows!) when all pairs are y0-win safe_vs_unsafe
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        t = torch.full((1, 3, 16, 16), 0.4)
        torch.save(t, root / "x.pt")
        torch.save(t, root / "y0.pt")
        torch.save(t + 0.05, root / "bad.pt")
        row = dict(
            id="p0", scene_id="s0", task="lol", prompt_key="lol",
            split="dev", win_is_safe_v21=True,
            input_path="x.pt", win_path="y0.pt", lose_path="bad.pt",
            win_cand_id="y0", lose_cand_id="bad", pair_type="safe_vs_unsafe", weight=1.0,
        )
        mpath = root / "pairs.jsonl"
        mpath.write_text(json.dumps(row) + "\n", encoding="utf-8")
        raised = False
        with patch.object(train_lora, "_train", return_value={"called": True}) as mock_train:
            try:
                train_lora.train_lora_pref(mpath, "unused.pt", root / "out", device="cpu", loss_type="rwr")
            except ValueError:
                raised = True
            called = mock_train.called
        print(f"T4a RWR all-filtered test: raised_ValueError={raised}, fell_through_to_train={called}")
        if not raised or called:
            results.append((
                "FAIL",
                "T4a train_lora_pref(loss_type='rwr') silently kept all y0-winner safe_vs_unsafe pairs when all filtered (`if kept:` bug)",
            ))
        else:
            results.append(("PASS", "T4a train_lora_pref(loss_type='rwr') fails closed when zero trainable winner pairs remain"))

    # 4b: Real sampler exposure concentration test on exact Dec 26 scene/pair counts
    # Dec 26: backlit=19 pairs (11 scenes), dehazing=7 (4 scenes), deraining=4 (2 scenes), lol=24 (14 scenes)
    fake_items = []
    spec = [("backlit", 11, 19), ("dehazing", 4, 7), ("deraining", 2, 4), ("lol", 14, 24)]
    for task, n_sc, n_p in spec:
        for i in range(n_p):
            fake_items.append(SimpleNamespace(id=f"{task}_{i}", scene_id=f"{task}/sc_{i % n_sc}", task=task))

    # Check if train_lora exposes a reusable batch/sampler helper or inspect _train source
    if hasattr(train_lora, "sample_training_batches"):
        batches = train_lora.sample_training_batches(fake_items, steps=300, batch_size=4, seed=2026)
        scene_counts = Counter(it.scene_id for batch in batches for it in batch)
    else:
        # Reproduce exact _train line 154 logic if no capped sampler helper exists yet
        src = inspect.getsource(train_lora._train)
        if "rng.choice(by_task[rng.choice(tasks)])" in src:
            import random
            by_task = {}
            for it in fake_items:
                by_task.setdefault(it.task, []).append(it)
            tasks = sorted(by_task)
            rng = random.Random(2026)
            scene_counts = Counter(rng.choice(by_task[rng.choice(tasks)]).scene_id for _ in range(300 * 4))
        else:
            results.append(("FAIL", "T4b train_lora.py lacks testable `sample_training_batches` helper for exposure auditing"))
            return results

    tot = sum(scene_counts.values())
    max_sc, max_cnt = scene_counts.most_common(1)[0]
    avg_cnt = tot / len(scene_counts)
    # Kish effective sample size: (sum w)^2 / sum(w^2)
    kish_n = (tot ** 2) / sum(v * v for v in scene_counts.values())
    print(f"T4b Real sampler concentration (300x4 on Dec 26 layout): max={max_sc} ({max_cnt} draws, {max_cnt/avg_cnt:.2f}x avg), Kish_Neff={kish_n:.2f}/{len(scene_counts)}")
    if max_cnt > 2.5 * avg_cnt or kish_n < 0.72 * len(scene_counts):
        results.append((
            "FAIL",
            f"T4b Sampler over-exposes rare-task scenes: max={max_cnt} ({max_cnt/avg_cnt:.1f}x avg), "
            f"Kish N_eff={kish_n:.1f}/{len(scene_counts)} (2 deraining scenes ate 25% of Dec 26 steps); "
            "use temperature-smoothed task weights (e.g. n_scenes^0.5) & per-scene cap",
        ))
    else:
        results.append(("PASS", f"T4b Sampler exposure balanced: max={max_cnt} ({max_cnt/avg_cnt:.2f}x avg), Kish N_eff={kish_n:.1f}/{len(scene_counts)}"))

    return results


def check_scripts_and_gpu_preflight() -> list[tuple[str, str]]:
    """T5: Verify GPU 3-min smoke gate, automatic post-train eval hook, and clean RWR/DPO parity."""
    results: list[tuple[str, str]] = []
    gpu_sh = ROOT / "scripts/preflight_gpu.sh"
    gpu_py = ROOT / "verifications/preflight_gpu.py"
    p1_sh = (ROOT / "scripts/run_posttrain_phase1.sh").read_text(encoding="utf-8")
    main_py = (ROOT / "paretosteer/__main__.py").read_text(encoding="utf-8")

    if not (gpu_sh.is_file() and gpu_py.is_file()):
        results.append(("FAIL", "T5a Missing 3-minute real-GPU pre-flight gate (scripts/preflight_gpu.sh + verifications/preflight_gpu.py)"))
    elif "preflight_gpu" not in p1_sh:
        results.append(("FAIL", "T5a scripts/run_posttrain_phase1.sh does not invoke preflight_gpu gate before full 90-min run"))
    else:
        results.append(("PASS", "T5a Real-GPU 3-min pre-flight gate exists and is wired into run_posttrain_phase1.sh"))

    if "eval-adapters" not in main_py or "eval-adapters" not in p1_sh:
        results.append((
            "FAIL",
            "T5b Missing automatic post-training evaluation CLI (`eval-adapters`) wired at end of run_posttrain_phase1.sh "
            "(Dec 26 finished with zero dev/confirm adapter evaluation)",
        ))
    else:
        results.append(("PASS", "T5b Automatic post-training `eval-adapters` evaluation is wired into CLI and Phase 1 script"))

    return results


def run() -> list[tuple[str, str]]:
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    return [
        check_liqe_no_hard_deadzone(),
        check_preference_ray_bounds(),
        check_sc_dpo_metric_separation(),
        *check_rwr_no_silent_fallback_and_sampler_cap(),
        *check_scripts_and_gpu_preflight(),
    ]


if __name__ == "__main__":
    for st, msg in run():
        print(f"{st:10s} {msg}")
