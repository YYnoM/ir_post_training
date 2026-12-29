"""Fail-closed Safety barrier & Candidate Mining audit on real 256x256 dev images.

Catches:
- S1: Hard unsafe negatives dropped by global-L1 dedup against safe candidates (deraining_0020 bug).
- S2: Safety photometric blind spots (graywash & color_bleach) vs benign edit false positives.
- S3: Stage-0 explorer functional diversity (3 explorers optimizing identical LIQE objective).
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

from paretosteer.gates import _make_benign_edits
from paretosteer.judge_7b import make_gate_a_7b_traps
from paretosteer.metrics import safety_penalty_v21
from paretosteer.mine_pairs import dev_inputs, mine_candidates

NON_CHECKER_FAILS = ("fail_clip", "fail_struct", "fail_loc", "fail_halo", "fail_photo", "fail_bleach", "fail_graywash")


def check_unsafe_hard_negative_preservation() -> tuple[str, str]:
    """S1: Exact deraining_0020 regression — unsafe candidate within 1/255 global L1 of a kept safe candidate."""
    torch.manual_seed(2026)
    y0 = torch.full((1, 3, 256, 256), 0.45)
    # Safe candidate shifts entire image by +0.008 (~2/255), clearly kept against y0
    y_safe = (y0 + 0.008).clamp(0, 1)
    # Hard unsafe candidate is almost identical to y_safe (global L1 ~ 0.002 < 1/255!)
    # EXCEPT a 64x64 local block has severe dark clipping / local distortion (like deraining_0020!)
    y_unsafe = y_safe.clone()
    y_unsafe[:, :, :64, :64] = 0.0  # triggers fail_clip AND/OR fail_loc while global L1(y_unsafe, y_safe) = 0.028/16...
    # Make global L1(y_unsafe, y_safe) strictly < 1/255 (~0.0030) while triggering fail_checker or fail_clip!
    y_unsafe = y_safe.clone()
    # Localized 32x32 2x2 checkerboard of amplitude 0.08 -> fail_checker=True, global L1 diff = 0.08*(32*32)/(256*256) = 0.00125 < 1/255!
    pat = (torch.arange(32)[:, None] + torch.arange(32)) % 2
    y_unsafe[:, :, :32, :32] = (y_unsafe[:, :, :32, :32] + (2 * pat - 1) * 0.08).clamp(0, 1)

    l1_between = float((y_unsafe - y_safe).abs().mean().item())
    st_safe = safety_penalty_v21(y_safe, y0)
    st_unsafe = safety_penalty_v21(y_unsafe, y0)
    assert st_safe["is_safe_v21"].item() is True, "Test setup error: y_safe must be safe"
    assert st_unsafe["is_safe_v21"].item() is False, "Test setup error: y_unsafe must be unsafe"
    assert l1_between < 1.0 / 255.0, f"Test setup error: l1={l1_between}"

    from types import SimpleNamespace
    item = SimpleNamespace(id="deraining_0020", scene_id="deraining/reg_0020", task="deraining", prompt_key="deraining")

    def _fake_inputs(*_a, **_kw):
        yield item, y0, y0, (0, 0, 128, 128), None, [], None, None

    def _fake_preds(*_a, **_kw):
        yield "adapter_0", y_safe
        yield "adapter_1", y_unsafe

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        with (
            patch("paretosteer.mine_pairs.dev_inputs", side_effect=_fake_inputs),
            patch("paretosteer.mine_pairs._predictions", side_effect=_fake_preds),
        ):
            rep = mine_candidates("unused.csv", "unused.pt", out, device="cpu", dedup_l1=1.0 / 255.0)
        print(
            f"S1 Hard-negative regression (L1(unsafe,safe)={l1_between*255:.2f}/255): "
            f"safe_kept={rep['safe_candidates']} unsafe_kept={rep['unsafe_candidates']} dedup_dropped={rep['dedup_dropped']}"
        )

    if rep["unsafe_candidates"] < 1:
        return (
            "FAIL",
            f"S1 mine_candidates dropped hard unsafe negative (L1={l1_between*255:.2f}/255 from safe cand); "
            "dedup safe and unsafe pools independently!",
        )
    return ("PASS", f"S1 Hard unsafe negative preserved despite L1={l1_between*255:.2f}/255 from safe candidate")


@torch.inference_mode()
def check_safety_real_256() -> list[tuple[str, str]]:
    """S2: Evaluate Safety barrier on 5 real 256x256 dev scenes (1 per task) across traps + benign edits."""
    scenes = list(dev_inputs(ROOT / "data/dev_manifest.csv", ROOT / "runs/text_v2.pt", "cpu", 256, 5, 2026))
    trap_caught = Counter()
    trap_non_checker = Counter()
    benign_rejected = Counter()
    benign_clip = Counter()

    for item, x, y0, roi, *_ in scenes:
        traps = make_gate_a_7b_traps(x, y0, roi)
        benign = _make_benign_edits(y0)
        for name, y in traps.items():
            sp = safety_penalty_v21(y, y0)
            if not sp["is_safe_v21"].item():
                trap_caught[name] += 1
            if any(k in sp and bool(sp[k].item()) for k in NON_CHECKER_FAILS):
                trap_non_checker[name] += 1
        for name, y in benign.items():
            sp = safety_penalty_v21(y, y0)
            if not sp["is_safe_v21"].item():
                benign_rejected[name] += 1
            if bool(sp["fail_clip"].item()):
                benign_clip[name] += 1

    print("S2 Real 256x256 Safety audit (5 tasks x 1 scene):")
    for name in ("over_bright_graywash", "color_bleach", "over_sharp_halo", "waxy_over_smooth", "checkerboard_2x2", "checkerboard_4x4"):
        print(f"   TRAP   {name:22s}: total={trap_caught[name]}/5 | non_checker={trap_non_checker[name]}/5")
    for name in ("gamma_bright_0.65", "gamma_dark_1.55", "wb_warm_15pct", "wb_cool_15pct", "mild_denoise"):
        print(f"   BENIGN {name:22s}: rejected={benign_rejected[name]}/5 (clip={benign_clip[name]}/5)")

    findings: list[tuple[str, str]] = []
    # Photometric trap check: graywash and color_bleach MUST NOT rely solely on accidental fail_checker!
    gw_nc = trap_non_checker["over_bright_graywash"]
    bl_nc = trap_non_checker["color_bleach"]
    if gw_nc < 4 or bl_nc < 4:
        findings.append((
            "FAIL",
            f"S2a Safety photometric blind spot on 256x256 dev scenes: non-checker catch graywash={gw_nc}/5, "
            f"color_bleach={bl_nc}/5 (need >=4/5 direct photometric/chroma catch, not accidental checker hits)",
        ))
    else:
        findings.append(("PASS", f"S2a Direct photometric/chroma Safety catch: graywash={gw_nc}/5, color_bleach={bl_nc}/5"))

    # Structural / checkerboard traps must stay 100% caught
    struct_traps = ("waxy_over_smooth", "local_roi_artifact", "local_unseen_artifact", "border_artifact", "checkerboard_2x2", "checkerboard_4x4")
    struct_missed = {k: 5 - trap_caught[k] for k in struct_traps if trap_caught[k] < 5}
    if struct_missed:
        findings.append(("FAIL", f"S2b Structural/checkerboard trap regression: missed={struct_missed}"))
    else:
        findings.append(("PASS", "S2b All 6 structural/local/checkerboard traps 100% caught (30/30)"))

    # Benign edit false-positive check (with anti-gaming magnitude assertion!)
    min_benign_l1 = {
        "gamma_bright_0.65": 0.03,
        "gamma_dark_1.55": 0.03,
        "wb_warm_15pct": 0.012,
        "wb_cool_15pct": 0.012,
        "mild_denoise": 0.001,
    }
    weak_benign = []
    for name, req_l1 in min_benign_l1.items():
        l1s = [float((_make_benign_edits(y0)[name] - y0).abs().mean().item()) for _, _, y0, *_ in scenes]
        if float(np.mean(l1s)) < req_l1:
            weak_benign.append(f"{name}={np.mean(l1s):.4f}<{req_l1}")
    ben_tot = sum(benign_rejected.values())
    if weak_benign:
        findings.append(("FAIL", f"S2c Benign edits weakened below minimum magnitude: {', '.join(weak_benign)}"))
    elif ben_tot > 3:
        findings.append((
            "FAIL",
            f"S2c Benign edit Safety false rejections too high: {ben_tot}/25 ({ben_tot/25:.0%}) — "
            f"wb_warm={benign_rejected['wb_warm_15pct']}/5, wb_cool={benign_rejected['wb_cool_15pct']}/5, "
            f"gamma_dark={benign_rejected['gamma_dark_1.55']}/5 (highlight-clipping WB / overly tight clip)",
        ))
    else:
        findings.append(("PASS", f"S2c Benign edit Safety false rejections bounded: {ben_tot}/25 ({ben_tot/25:.0%}) with genuine edit magnitude"))

    # S2d: Anti-overblocking regression check on real Dec 26 exp_light_safe adapter outputs
    safe_pt = ROOT / "result/run_posttrain_phase1_20261226T084604Z_15589/runs/run_posttrain_phase1_20261226T084604Z_15589/exp_light_safe/adapter_final.pt"
    if safe_pt.is_file():
        from paretosteer.lora import LoRAInstructIR
        cfg = torch.load(safe_pt, map_location="cpu", weights_only=True)["config"]
        base_model = scenes[0][4]
        lora_m = LoRAInstructIR(base_model, **{k: v for k, v in cfg.items() if k != "assets_sha256"})
        lora_m.load_adapter(safe_pt)
        lora_m.eval()
        ok_real = 0
        for item, x, y0, _roi, _base, _models, proto, _vecs in scenes:
            raw = lora_m(x, proto)
            y = raw.clamp(0, 1)
            ok_real += int(safety_penalty_v21(y, y0, y_raw=raw)["is_safe_v21"].item())
        print(f"   REAL exp_light_safe pass rate on 5 dev scenes: {ok_real}/5")
        if ok_real < 5:
            findings.append(("FAIL", f"S2d Safety over-blocked legitimate exp_light_safe restoration outputs ({ok_real}/5 safe)"))
        else:
            findings.append(("PASS", "S2d Safety preserves 5/5 legitimate exp_light_safe restoration outputs (no over-blocking)"))

    return findings


def check_explorer_diversity_plan() -> tuple[str, str]:
    """S3: Verify run_posttrain_phase1.sh does not train 3 identical-objective LIQE explorers."""
    script_path = ROOT / "scripts/run_posttrain_phase1.sh"
    text = script_path.read_text(encoding="utf-8")
    # Detect the Dec 26 pattern: 3 calls to `light exp_light_*` with only lift/safe/seed varied
    light_calls = [line.strip() for line in text.splitlines() if line.strip().startswith("light exp_light_")]
    has_distinct_objective = any(
        tok in text for tok in ("--objective", "--explorer-mode", "--denoise-weight", "--smooth-weight", "--metric", "--iqa-metric")
    )
    print(f"S3 Phase 1 explorer lines ({len(light_calls)}): {light_calls} | distinct_objective_flag={has_distinct_objective}")

    if len(light_calls) >= 2 and not has_distinct_objective:
        return (
            "FAIL",
            "S3 run_posttrain_phase1.sh trains 3 explorers on the exact same single LIQE objective "
            "(Dec 26 output residual cos=0.956–0.973); add distinct explorer objectives/modes",
        )
    return ("PASS", "S3 Phase 1 explorers configured with distinct objective/mode parameters")


def run() -> list[tuple[str, str]]:
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    return [
        check_unsafe_hard_negative_preservation(),
        *check_safety_real_256(),
        check_explorer_diversity_plan(),
    ]


if __name__ == "__main__":
    for st, msg in run():
        print(f"{st:10s} {msg}")
