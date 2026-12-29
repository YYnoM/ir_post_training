"""Fail-closed 7B VLM Judge protocol & real-archive regression audit.

Replaces mock-only WARN checks with hard FAIL gates backed by actual Dec 23 / Dec 26
archived VLM outputs and strict inspection of judge_7b.py runtime contracts.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

from paretosteer import judge_7b as judge


def _latest_matching(pattern: str) -> Path | None:
    matches = sorted((ROOT / "result").glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def check_stage1_real_replay() -> tuple[str, str]:
    """J1: Replay ALL real VisualQuality-R1-7B outputs from the latest Phase 1 archive.

    Dec 26 bug: parse_quality_score(..., min_val=1.0) rejected 122/122 valid [0.00, 0.80]
    floats and wiped out 23/24 denoising and 9/24 deraining scenes before Stage 2.
    """
    s1_path = _latest_matching("run_posttrain_phase1_*/runs/*/score/stage1_scores.jsonl")
    q_path = _latest_matching("run_posttrain_phase1_*/runs/*/mine/candidate_queue.jsonl")
    if not s1_path or not q_path:
        return ("ADVISORY", "J1 No archived stage1_scores.jsonl found for real-output replay")

    s1_rows = [json.loads(line) for line in s1_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    queue = [json.loads(line) for line in q_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    scene_task = {s["scene_id"]: s["task"] for s in queue}

    # Probe what _QwenJudge._score_ex actually calls (not a toy lambda!)
    src = inspect.getsource(judge._QwenJudge._score_ex)
    min_val_arg = 1.0 if "min_val=1.0" in src or "min_val=1," in src else 0.0

    # Test real outputs through actual _QwenJudge._score_ex with mocked _generate
    dummy = object.__new__(judge._QwenJudge)
    ok_total = 0
    ok_by_task = Counter()
    tot_by_task = Counter()
    per_scene_cands_ok = defaultdict(int)
    for row in s1_rows:
        t = scene_task.get(row["scene_id"], "unknown")
        tot_by_task[t] += 1
        dummy._generate = lambda *_a, _raw=row["raw"], **_kw: (_raw, False)
        val, ok, *_ = judge._QwenJudge._score_ex(dummy, None)
        if ok and val is not None:
            ok_total += 1
            ok_by_task[t] += 1
            if row["cand_id"] != "y0":
                per_scene_cands_ok[row["scene_id"]] += 1

    zero_shortlist_by_task = Counter()
    for s in queue:
        safe = [c for c in s["candidates"] if c["is_safe_v21"]]
        if safe and per_scene_cands_ok[s["scene_id"]] == 0:
            zero_shortlist_by_task[s["task"]] += 1

    print(f"J1 Stage-1 real replay ({s1_path.parent.parent.name}): parsed={ok_total}/{len(s1_rows)} (min_val_in_code~={min_val_arg})")
    for t in sorted(tot_by_task):
        print(f"   {t:10s}: {ok_by_task[t]:3d}/{tot_by_task[t]:3d} ({ok_by_task[t]/tot_by_task[t]:.1%}) | zero_shortlist={zero_shortlist_by_task[t]}")

    # Also test shortlist fallback when Stage 1 produces None on all candidates of a scene
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = torch.full((1, 3, 32, 32), 0.4)
        good = ref + 0.02
        torch.save(ref, root / "y0.pt")
        torch.save(good, root / "g.pt")
        scene = dict(
            id="s0", scene_id="denoising/toy", task="denoising", prompt_key="denoising",
            split="dev", input_path="y0.pt",
            y0=dict(cand_id="y0", source="y0", pt_path="y0.pt", is_safe_v21=True),
            candidates=[dict(cand_id="g", source="adapter_0", pt_path="g.pt", is_safe_v21=True, l1_to_y0=0.02, c_total_v21=0.0)],
        )
        (root / "q.jsonl").write_text(json.dumps(scene) + "\n", encoding="utf-8")

        class AlwaysFailS1(judge.Base7BJudge):
            single = True
            def _score_ex(self, img):
                return None, False, "garbage", 1.0, False

        class AlwaysWinS2(judge.Base7BJudge):
            def _compare_once(self, a, b, x, prompt):
                return "Image A" if torch.equal(a, good) else "Image B"

        def _fake_build(backend, *_a, **_kw):
            return AlwaysFailS1() if backend == "visualquality_r1" else AlwaysWinS2()

        with patch.object(judge, "build_7b_judge", side_effect=_fake_build):
            rep = judge.score_candidate_queue_7b(root / "q.jsonl", root / "out", judge_device="cpu")
        fallback_duels = rep["stage2_total_duels"]

    print(f"   Fallback shortlist test (all Stage-1 scores None): stage2_total_duels={fallback_duels}")

    if ok_total < len(s1_rows):
        return (
            "FAIL",
            f"J1 Stage-1 real replay dropped {len(s1_rows)-ok_total}/{len(s1_rows)} valid VQ-R1 scores "
            f"(zero_shortlist={dict(zero_shortlist_by_task)}); allow [0,5] & separate format_ok/range_ok",
        )
    if fallback_duels < 1:
        return ("FAIL", "J1 Stage-1 shortlist has NO fallback when scores are missing (silently skips Stage 2)")
    return ("PASS", f"J1 Stage-1 real replay recovered {ok_total}/{len(s1_rows)} (100%) & fallback shortlist active")


def check_qinsight_protocol_and_task_label() -> list[tuple[str, str]]:
    """J2: Enforce official Q-Insight binary protocol, task-name routing, and processor/grid checks."""
    results: list[tuple[str, str]] = []
    ref, a, b = [torch.full((1, 3, 16, 16), v) for v in (0.0, 0.4, 0.8)]
    processor, model = Mock(), Mock()
    processor.return_value = {"input_ids": torch.tensor([[1]]), "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]])}
    processor.tokenizer.eos_token_id = model.generation_config.eos_token_id = 2
    processor.batch_decode.return_value = ["<think>A is cleaner.</think><answer>Image A</answer>"]
    model.generate.return_value = torch.tensor([[1, 5, 2]])
    model.to.return_value = model.eval.return_value = model.requires_grad_.return_value = model
    factory = Mock(return_value=processor)
    fake_tf = SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=factory),
        Qwen2_5_VLForConditionalGeneration=SimpleNamespace(from_pretrained=Mock(return_value=model)),
    )
    with patch.dict(sys.modules, transformers=fake_tf):
        expert = judge.build_7b_judge("q_insight_cmp", device="cpu", offline=True)
        expert._compare_once_ex(a, b, ref, "backlit")

    messages = processor.apply_chat_template.call_args.args[0]
    prompt_blob = json.dumps(messages)
    gen_kwargs = model.generate.call_args.kwargs
    proc_kwargs = factory.call_args.kwargs
    print("J2 q_insight_cmp prompt:", prompt_blob)

    # Check 2a: Official binary prompt (no Similar escape hatch by default)
    if "Similar" in prompt_blob or "comparable" in prompt_blob.lower():
        results.append((
            "FAIL",
            "J2a q_insight_cmp prompt injects out-of-distribution 'Similar/comparable' escape hatch "
            "(caused 52.1% double-tie in Dec 26); align default with official binary Image A / Image B protocol",
        ))
    else:
        results.append(("PASS", "J2a q_insight_cmp prompt uses official binary Image A / Image B protocol"))

    # Check 2b: use_fast=False and use_cache=True
    if proc_kwargs.get("use_fast") is not False or gen_kwargs.get("use_cache") is not True:
        results.append(("FAIL", f"J2b Missing mandatory inference guards: proc={proc_kwargs}, gen_cache={gen_kwargs.get('use_cache')}"))
    else:
        results.append(("PASS", "J2b Inference guards enforced (use_fast=False, use_cache=True)"))

    # Check 2c: Backlit task routing — judge must receive scene['task'], NOT prompt_key ('lol')!
    seen_prompts: list[str | None] = []

    class RecordingJudge(judge.Base7BJudge):
        def _compare_once(self, a, b, x, prompt):
            seen_prompts.append(prompt)
            return "Image A" if torch.equal(a, x) else "Image B"

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = torch.full((1, 3, 32, 32), 0.3)
        y0 = torch.full((1, 3, 32, 32), 0.5)
        y1 = torch.full((1, 3, 32, 32), 0.52)
        for nm, t in (("x", x), ("y0", y0), ("y1", y1)):
            torch.save(t, root / f"{nm}.pt")
        scene = dict(
            id="b0", scene_id="backlit/baid_0", task="backlit", prompt_key="lol",
            split="dev", input_path="x.pt",
            y0=dict(cand_id="y0", source="y0", pt_path="y0.pt", is_safe_v21=True),
            candidates=[dict(cand_id="y1", source="adapter_0", pt_path="y1.pt", is_safe_v21=True, l1_to_y0=0.02, c_total_v21=0.0)],
        )
        (root / "q.jsonl").write_text(json.dumps(scene) + "\n", encoding="utf-8")
        with patch.object(judge, "build_7b_judge", return_value=RecordingJudge()):
            judge.score_candidate_queue_7b(root / "q.jsonl", root / "out_s", stage1_backend="none", judge_device="cpu")

        # Also test run_gate_a_7b task routing!
        gate_prompts: list[str | None] = []

        class GateRecJudge(judge.Base7BJudge):
            def _compare_once(self, a, b, x, prompt):
                gate_prompts.append(prompt)
                return "Image A"

        item = SimpleNamespace(scene_id="backlit/baid_0", prompt_key="lol", task="backlit")
        with (
            patch.object(judge, "dev_inputs", return_value=[(item, x, y0, (0, 0, 16, 16))]),
            patch.object(judge, "build_7b_judge", return_value=GateRecJudge()),
        ):
            gate_rep = judge.run_gate_a_7b(None, None, root / "out_g", device="cpu")
        gate_duel_first = json.loads((root / "out_g/gate_a_7b_duels.jsonl").read_text(encoding="utf-8").splitlines()[0])

    print(f"J2c Backlit judge task labels: score_queue={set(seen_prompts)} gate_a={set(gate_prompts)}")
    if any(p != "backlit" for p in (*seen_prompts, *gate_prompts)):
        results.append((
            "FAIL",
            f"J2c Backlit judge prompt leaked prompt_key='lol' instead of task='backlit' "
            f"(score={set(seen_prompts)}, gate={set(gate_prompts)})",
        ))
    else:
        results.append(("PASS", "J2c Both Gate A-7B and Stage-2 queue route item.task ('backlit') to judge"))

    # Check 2d: Diagnostic observability in Gate A-7B report & duel rows
    required_report_keys = {"double_tie_rate", "one_sided_tie_rate", "fixed_position_rate", "both_decisive_swap_consistency"}
    missing_rep = sorted(required_report_keys - set(gate_rep.keys()))
    required_duel_keys = {"is_safe_v21", "fail_clip", "fail_struct", "fail_loc", "fail_halo", "fail_checker"}
    missing_duel = sorted(required_duel_keys - set(gate_duel_first.keys()))
    if missing_rep or missing_duel:
        results.append((
            "FAIL",
            f"J2d Gate A-7B observability incomplete: missing report keys={missing_rep}, missing duel safety keys={missing_duel}",
        ))
    else:
        results.append(("PASS", "J2d Gate A-7B logs full confusion-matrix rates and per-duel Safety sub-terms"))

    return results


def check_parsers_and_archived_duels() -> tuple[str, str]:
    """J3: Verify parser rejects Dec 23 garbage and parses 100% of Dec 26 Q-Insight replies."""
    bad_path = ROOT / "result/run_gate_a_7b_20261223T065647Z_8721/runs/run_gate_a_7b_20261223T065647Z_8721/q_insight_cmp/gate_a_7b_duels.jsonl"
    good_path = _latest_matching("run_gate_a_7b_20261226*/runs/*/q_insight_cmp/gate_a_7b_duels.jsonl")
    issues = []
    bad_checked = good_checked = None
    if bad_path.is_file():
        rows = [json.loads(line) for line in bad_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        bad_ok = sum(judge.parse_pair_choice(r[k])[1] for r in rows for k in ("raw_fwd", "raw_rev"))
        bad_checked = f"{bad_ok}/{2 * len(rows)}"
        if bad_ok != 0:
            issues.append(f"Dec 23 garbage falsely parsed {bad_ok} replies")
    if good_path and good_path.is_file():
        rows = [json.loads(line) for line in good_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        good_ok = sum(judge.parse_pair_choice(r[k])[1] for r in rows for k in ("raw_fwd", "raw_rev"))
        tot = 2 * len(rows)
        good_checked = f"{good_ok}/{tot}"
        if good_ok != tot:
            issues.append(f"Dec 26 valid replies parsed only {good_ok}/{tot}")
    # Also check always-y0 judge cannot pass Gate A-7B
    ref = 0.2 + 0.6 * torch.rand(1, 3, 32, 32)
    item = SimpleNamespace(scene_id="toy", prompt_key="lol", task="lol")

    class PickY0(judge.Base7BJudge):
        def _compare_once(self, a, b, x, prompt):
            return "Image A" if torch.equal(a, ref) else "Image B"

    with TemporaryDirectory() as tmp:
        with (
            patch.object(judge, "dev_inputs", return_value=[(item, ref * 0.8, ref, (0, 0, 16, 16))]),
            patch.object(judge, "build_7b_judge", return_value=PickY0()),
        ):
            rep = judge.run_gate_a_7b(None, None, Path(tmp), device="cpu")
        if rep["automated_verdict"] == "GATE_A_7B_PASS":
            issues.append("Always-pick-y0 judge falsely passed Gate A-7B")
    if issues:
        return ("FAIL", "J3 " + "; ".join(issues))
    if bad_checked is None or good_checked is None:
        return ("ADVISORY", f"J3 Missing historical archive(s) (dec23={bad_checked}, dec26={good_checked}); always-y0 judge blocked")
    return ("PASS", f"J3 Parser rejects Dec 23 garbage ({bad_checked}), parses Dec 26 ({good_checked}), blocks always-y0 judge")


def run() -> list[tuple[str, str]]:
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    return [
        check_stage1_real_replay(),
        *check_qinsight_protocol_and_task_label(),
        check_parsers_and_archived_duels(),
    ]


if __name__ == "__main__":
    for st, msg in run():
        print(f"{st:10s} {msg}")
