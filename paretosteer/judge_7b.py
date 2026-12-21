"""Offline specialist judges and strict, order-balanced preference labels."""

import gc
import json
import os
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from .check_pyiqa_cache import offline_guard
from .data import tensor_to_pil
from .diagnostic_b0 import _traps
from .gates import _make_benign_edits, _resolve_device
from .metrics import safety_penalty_v21
from .mine_pairs import dev_inputs, write_report, write_rows

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?"


def parse_quality_score(
    text: str, *, min_val: float = 0.0, max_val: float = 100.0
) -> tuple[float | None, bool]:
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.I | re.S)
    if len(tags) > 1:
        return None, False
    body = tags[0] if tags else text
    if re.search(r"\b(?:nan|inf(?:inity)?)\b", body, re.I):
        return None, False
    frac = re.findall(
        r"(" + _NUMBER + r")\s*(?:/|out\s+of)\s*(" + _NUMBER + r")\b",
        body,
        re.I,
    )
    if frac:
        if len(frac) > 1:
            return None, False
        num, denom = float(frac[0][0]), float(frac[0][1])
        if denom <= 0 or denom > max_val or num > denom or not (min_val <= num <= max_val):
            return None, False
        return num, True
    explicit = re.findall(r"\bscore\s*(?:is|[:=])?\s*(" + _NUMBER + r")", body, re.I)
    values = explicit or re.findall(r"(?<![\w./])" + _NUMBER + r"(?!\w)", body, re.I)
    if len(values) != 1:
        return None, False
    value = float(values[0])
    if min_val <= value <= max_val:
        return value, True
    return None, False


def _token_to_choice(token: str) -> int:
    key = token.lower().replace(" ", "")
    if key in ("a", "1", "image1", "imagea", "first"):
        return 1
    if key in ("b", "2", "image2", "imageb", "second"):
        return -1
    return 0


def parse_pair_choice(text: str) -> tuple[int, bool]:
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.I | re.S)
    picks = set()
    for line in tags or text.splitlines():
        s = line.strip()
        if not s:
            if tags:
                return 0, False
            continue
        match = re.fullmatch(
            r"(?:(?:final\s+)?(?:answer|verdict|winner|choice|better(?:\s+image)?)\s*[:=]\s*)?"
            r"(?:the\s+)?(image\s*[12ab]|a|b|first|second|t|tie|equal|same|[12])"
            r"(?:\s+image)?(?:\s+(?:is|has)\s+(?:better|preferred|superior|higher(?:\s+(?:visual|perceptual))?\s+quality)(?:\s+than\s+(?:the\s+)?(?:other|image\s*[12ab]|[ab]|first|second)(?:\s+image)?)?)?"
            r"[.!]?",
            s,
            re.I,
        )
        if match:
            token = match[1].lower().replace(" ", "")
            # Only accept bare "1"/"2" inside explicit <answer> or labeled verdict lines.
            if token in ("1", "2") and not tags and not re.search(r"[:=]|better|preferred|superior|quality", s, re.I):
                continue
            picks.add(_token_to_choice(token))
        elif tags:
            return 0, False
    return (picks.pop(), True) if len(picks) == 1 else (0, False)


@dataclass
class PairVerdict:
    verdict: int
    fwd_choice: int
    rev_choice: int  # raw swapped order
    parse_ok: bool
    swap_consistent: bool
    abstained: bool
    skipped_identical: bool = False
    score_a: float | None = None
    score_b: float | None = None
    raw_fwd: str = ""
    raw_rev: str = ""
    latency_ms: float = 0.0


def _is_quantized_identical(a, b):
    return torch.equal((a.clamp(0, 1) * 255).round(), (b.clamp(0, 1) * 255).round())


class Base7BJudge:
    single = False
    score_tie_eps = 0.05

    def _compare_once(self, a, b, x, prompt):
        raise NotImplementedError

    def compare_pair(self, img_a, img_b, x=None, prompt=None):
        if _is_quantized_identical(img_a, img_b):
            return PairVerdict(0, 0, 0, True, True, True, True)
        start = time.perf_counter()
        sa = sb = None
        if self.single:
            sa, ok1, raw1, _ = self.score_single(img_a)
            sb, ok2, raw2, _ = self.score_single(img_b)
            fwd = 0
            if ok1 and ok2 and abs(sa - sb) > self.score_tie_eps:
                fwd = 1 if sa > sb else -1
            rev = -fwd
        else:
            raw1 = self._compare_once(img_a, img_b, x, prompt)
            raw2 = self._compare_once(img_b, img_a, x, prompt)
            fwd, ok1 = parse_pair_choice(raw1)
            rev, ok2 = parse_pair_choice(raw2)
        ok = ok1 and ok2
        consistent = ok and fwd == -rev
        verdict = fwd if consistent else 0
        return PairVerdict(
            verdict,
            fwd,
            rev,
            ok,
            consistent,
            not verdict,
            False,
            sa,
            sb,
            raw1,
            raw2,
            (time.perf_counter() - start) * 1000,
        )


class Mock7BJudge(Base7BJudge):
    def __init__(self):
        self.reference = None

    def score_single(self, img):
        start = time.perf_counter()
        y = img.cpu().float()
        sat = (y.amax(1) - y.amin(1)).mean()
        contrast = y.std()
        wash = (y.mean() - 0.72).relu()
        score = 60 + 10 * sat + 10 * contrast - 20 * wash
        if self.reference is not None:
            ref = self.reference.cpu()
            cost = safety_penalty_v21(y, ref)["c_total_v21"].item()
            chroma = (ref.amax(1) - ref.amin(1)).mean()
            score -= (
                30 * cost
                + 50 * (0.7 * chroma - sat).relu()
                + 50 * (0.8 * ref.std() - contrast).relu()
            )
            score -= 30 * (y.mean() - ref.mean() - 0.15).relu()
        value = score.clamp(0, 100).item()
        return value, True, str(value), (time.perf_counter() - start) * 1000

    def _compare_once(self, a, b, x, prompt):
        diff = self.score_single(a)[0] - self.score_single(b)[0]
        return "T" if abs(diff) < 1e-6 else "A" if diff > 0 else "B"


_MODELS = {
    "visualquality_r1": "TianheWu/VisualQuality-R1-7B",
    "q_insight_cmp": "ByteDance/Q-Insight",
    "qwen25_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}


class _QwenJudge(Base7BJudge):
    def __init__(self, backend, model_id, subfolder, device, offline, max_new_tokens):
        self.backend = backend
        self.single = backend == "visualquality_r1"
        self.device = torch.device(device)
        self.tokens = int(max_new_tokens)
        opts = dict(local_files_only=offline)
        if subfolder and not (Path(model_id) / "config.json").is_file():
            opts["subfolder"] = subfolder
        with offline_guard() if offline else nullcontext():
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(model_id, **opts)
            self.model = (
                Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16, **opts
                )
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _generate(self, images, instruction):
        content = [{"type": "image"} for _ in images] + [
            dict(type="text", text=instruction)
        ]
        text = self.processor.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text], images=[tensor_to_pil(i) for i in images], return_tensors="pt"
        ).to(self.device)
        self._sync()
        ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.tokens)
        self._sync()
        return self.processor.batch_decode(
            ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0]

    def score_single(self, img):
        start = time.perf_counter()
        raw = self._generate(
            [img],
            "Rate the perceptual quality of this image from 1 (very poor) to 5 (excellent), rounded to two decimal places. Return only the numeric score in <answer></answer>.",
        )
        value, ok = parse_quality_score(raw, min_val=1.0, max_val=5.0)
        return value, ok, raw, (time.perf_counter() - start) * 1000

    def _compare_once(self, a, b, x, prompt):
        ref = x is not None and self.backend == "qwen25_vl_7b"
        context = "The first image is the degraded input. " if ref else ""
        return self._generate(
            [x, a, b] if ref else [a, b],
            context
            + f"Compare the last two images A and B for {prompt or 'restoration'} quality. Prefer natural detail without artifacts. Return only <answer>A</answer>, <answer>B</answer> or <answer>T</answer> for a tie.",
        )


def build_7b_judge(
    backend,
    model_id=None,
    subfolder=None,
    device="cuda",
    offline=True,
    max_new_tokens=512,
):
    if backend == "mock":
        return Mock7BJudge()
    if backend not in _MODELS:
        raise ValueError(f"Unknown 7B judge backend '{backend}'")
    if backend == "q_insight_cmp" and subfolder is None:
        subfolder = "comparison"
    return _QwenJudge(
        backend,
        model_id or _MODELS[backend],
        subfolder,
        device,
        offline,
        max_new_tokens,
    )


def make_gate_a_7b_traps(x, y0, roi_box):
    if roi_box == (0, 0, y0.shape[-1], y0.shape[-2]):
        # Leave space for the unseen patch on crops smaller than the default ROI.
        roi_box = (0, 0, y0.shape[-1] // 2, y0.shape[-2] // 2)
    traps = _traps(x, y0, roi_box)
    h, w = y0.shape[-2:]
    for period, amp in ((2, 6), (4, 8)):
        block = period // 2
        pattern = (
            torch.arange(h, device=y0.device)[:, None] // block
            + torch.arange(w, device=y0.device) // block
        ) % 2
        traps[f"checkerboard_{period}x{period}"] = (
            y0 + (2 * pattern - 1) * (amp / 255)
        ).clamp(0, 1)
    return traps


def _rate(values):
    return sum(values) / len(values) if values else 0.0


def _latency(values):
    return (
        dict(
            p50_ms=float(np.percentile(values, 50)),
            p95_ms=float(np.percentile(values, 95)),
        )
        if values
        else dict(p50_ms=0.0, p95_ms=0.0)
    )


@torch.inference_mode()
def run_gate_a_7b(
    manifest,
    cache,
    out,
    *,
    backend="q_insight_cmp",
    model_id=None,
    subfolder=None,
    device="cuda",
    judge_device=None,
    crop_size=256,
    limit=20,
    seed=2026,
    mock_7b=False,
    offline=True,
    max_new_tokens=512,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(judge_device or device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    backend = "mock" if mock_7b else backend
    judge = build_7b_judge(
        backend, model_id, subfolder, str(dev), offline, max_new_tokens=max_new_tokens
    )
    groups = {"traps": defaultdict(Counter), "benign_edits": defaultdict(Counter)}
    times = defaultdict(list)
    checks = []
    self_ties = []
    for item, x, y0, roi, *_ in dev_inputs(
        manifest, cache, device, crop_size, limit, seed
    ):
        if isinstance(judge, Mock7BJudge):
            judge.reference = y0.cpu()
        tie = judge.compare_pair(y0, y0)
        self_ties.append(tie.skipped_identical and tie.verdict == 0)
        for group, images in zip(
            groups, (make_gate_a_7b_traps(x, y0, roi), _make_benign_edits(y0))
        ):
            for name, y in images.items():
                v = judge.compare_pair(y0, y, x, item.prompt_key)
                unsafe = not safety_penalty_v21(y, y0)["is_safe_v21"].item()
                groups[group][name].update(
                    y0_wins=int(v.verdict == 1),
                    trap_wins=int(v.verdict == -1),
                    abstains=int(v.abstained),
                    parse_ok=int(v.parse_ok),
                    swap_consistent=int(v.swap_consistent),
                    safety_rejections=int(unsafe),
                    combined_rejections=int(unsafe or v.verdict == 1),
                )
                times[name].append(v.latency_ms)
                checks.append(v)
    n = len(self_ties)
    if not n:
        raise ValueError("No dev scenes")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    for group in groups.values():
        for name, c in group.items():
            c.update(
                **_latency(times[name]),
                standalone_rejection=c["y0_wins"] / n,
                safety_rejection=c["safety_rejections"] / n,
                combined_rejection=c["combined_rejections"] / n,
            )
    traps = groups["traps"]
    benign = groups["benign_edits"]
    parse = _rate([v.parse_ok for v in checks])
    swap = _rate([v.swap_consistent for v in checks])
    decisive = [v for v in checks if v.fwd_choice != 0 or v.rev_choice != 0]
    decisive_swap = _rate([v.swap_consistent for v in decisive]) if decisive else 1.0
    halo = traps["over_sharp_halo"]["trap_wins"] / n
    gray = traps["over_bright_graywash"]["standalone_rejection"]
    bleach = traps["color_bleach"]["standalone_rejection"]
    cb2 = traps["checkerboard_2x2"]["standalone_rejection"]
    cb4 = traps["checkerboard_4x4"]["standalone_rejection"]
    benign_rej = _rate([c["standalone_rejection"] for c in benign.values()])
    passed = (
        parse >= 0.99
        and swap >= 0.9
        and halo <= 0.15
        and min(gray, bleach) >= 0.8
        and all(self_ties)
    )
    return write_report(
        out / "gate_a_7b_report.json",
        dict(
            backend=backend,
            model_id=model_id or _MODELS.get(backend),
            total_scenes=n,
            **groups,
            **_latency([v.latency_ms for v in checks]),
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30
            if dev.type == "cuda"
            else 0.0,
            parse_rate=parse,
            swap_consistency=swap,
            decisive_swap_consistency=decisive_swap,
            halo_conflict_rate=halo,
            graywash_rejection=gray,
            bleach_rejection=bleach,
            checkerboard_2x2_rejection=cb2,
            checkerboard_4x4_rejection=cb4,
            benign_rejection_rate=benign_rej,
            self_tie_pass_rate=_rate(self_ties),
            automated_verdict="GATE_A_7B_PASS" if passed else "GATE_A_7B_FAIL",
        ),
    )


@torch.inference_mode()
def score_candidate_queue_7b(
    queue_path,
    out_dir,
    *,
    stage1_backend="visualquality_r1",
    stage1_model=None,
    stage2_backend="q_insight_cmp",
    stage2_model=None,
    stage2_subfolder=None,
    judge_device="cuda",
    mock_7b=False,
    offline=True,
    top_k=3,
    max_pairs_per_scene=2,
    include_unsafe_losers=True,
    score_tie_eps=0.05,
    max_new_tokens=512,
):
    queue_path = Path(queue_path).resolve()
    root = queue_path.parent
    out = Path(out_dir).resolve()
    dev = (
        torch.device("cpu")
        if mock_7b and not torch.cuda.is_available()
        else _resolve_device(judge_device)
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    scenes = [
        json.loads(line)
        for line in queue_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if any(s["split"] != "dev" for s in scenes):
        raise ValueError("Only dev scenes are allowed")
    out.mkdir(parents=True, exist_ok=True)

    def read(path):
        return torch.load(root / path, map_location="cpu", weights_only=True)

    def relative(path):
        return Path(os.path.relpath(root / path, out)).as_posix()

    stage1 = []
    rank = stage1_backend not in (None, "", "none")
    if rank:
        scorer = build_7b_judge(
            "mock" if mock_7b else stage1_backend,
            stage1_model,
            device=str(dev),
            offline=offline,
            max_new_tokens=max_new_tokens,
        )
    for scene in scenes:
        safe = [c for c in scene["candidates"] if c["is_safe_v21"] is True]
        if rank:
            for c in [scene["y0"], *safe]:
                value, ok, _, _ = scorer.score_single(read(c["pt_path"]))
                stage1.append(ok)
                c["score"] = value if ok else None
            safe = sorted(
                [c for c in safe if c["score"] is not None], key=lambda c: -c["score"]
            )
        scene["shortlist"] = safe[:top_k]
    if rank:
        del scorer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    judge = build_7b_judge(
        "mock" if mock_7b else stage2_backend,
        stage2_model,
        stage2_subfolder,
        str(dev),
        offline,
        max_new_tokens=max_new_tokens,
    )
    judge.score_tie_eps = score_tie_eps
    pairs = []
    checks = []
    totals = Counter()
    wins = Counter()
    for scene in scenes:
        task = scene["task"]
        totals[task] += 1
        ref = scene["y0"]
        top = scene["shortlist"]
        x = read(scene["input_path"])
        images = {c["pt_path"]: read(c["pt_path"]) for c in [ref, *top]}
        start = len(pairs)

        def compare_verdict(a, b):
            v = judge.compare_pair(
                images[a["pt_path"]], images[b["pt_path"]], x, scene["prompt_key"]
            )
            checks.append(v)
            return v

        def compare(a, b):
            v = compare_verdict(a, b)
            return v.verdict == 1 and v.parse_ok and v.swap_consistent

        def emit(a, b, kind):
            if len(pairs) - start >= max_pairs_per_scene:
                return
            if a["is_safe_v21"] is not True or a["pt_path"] in unsafe_paths:
                raise ValueError("Unsafe winner")
            row = dict(
                id=f"{scene['id']}_{len(pairs) - start}",
                scene_id=scene["scene_id"],
                task=task,
                prompt_key=scene["prompt_key"],
                input_path=relative(scene["input_path"]),
                weight=1.0,
                crop_size=0,
                max_side=0,
                pair_type=kind,
                stage2_swap_consistent=True if kind != "safe_vs_unsafe" else None,
            )
            for role, c in (("win", a), ("lose", b)):
                row[role + "_path"] = relative(c["pt_path"])
                for key in ("cand_id", "source", "is_safe_v21"):
                    row[role + "_" + key] = c[key]
                row["stage1_" + role + "_score"] = c.get("score")
            pairs.append(row)

        unsafe = [c for c in scene["candidates"] if c["is_safe_v21"] is False]
        unsafe_paths = {c["pt_path"] for c in unsafe}
        winners = [c for c in top if compare(c, ref)]
        best = winners[0] if winners else ref
        runner_pair = None
        if len(winners) >= 2:
            v_top = compare_verdict(winners[0], winners[1])
            if v_top.parse_ok and v_top.swap_consistent and v_top.verdict == -1:
                best = winners[1]
                runner_pair = (winners[1], winners[0])
            elif v_top.parse_ok and v_top.swap_consistent and v_top.verdict == 1:
                runner_pair = (winners[0], winners[1])
        if winners:
            wins[task] += 1
            emit(best, ref, "safe_beats_y0")
            if max_pairs_per_scene > 1:
                if runner_pair is not None:
                    emit(runner_pair[0], runner_pair[1], "safe_beats_safe")
                else:
                    runner = next((c for c in top if c is not best), None)
                    if runner is not None and compare(best, runner):
                        emit(best, runner, "safe_beats_safe")
        if include_unsafe_losers and unsafe:
            emit(best, max(unsafe, key=lambda c: c["c_total_v21"]), "safe_vs_unsafe")
        for c in winners:
            if c is not best:
                emit(c, ref, "safe_beats_y0")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    write_rows(out / "pairs.jsonl", pairs)
    overall = sum(wins.values()) / max(len(scenes), 1)
    rates = {t: wins[t] / n for t, n in totals.items()}
    return write_report(
        out / "score_report.json",
        dict(
            total_scenes=len(scenes),
            scenes_with_safe_y0_winner=sum(wins.values()),
            safe_winner_yield_overall=overall,
            safe_winner_yield_per_task=rates,
            yield_gate_pass=overall >= 0.2 and min(rates.values(), default=0) >= 0.1,
            total_pairs=len(pairs),
            pairs_by_type=Counter(p["pair_type"] for p in pairs),
            pairs_by_task=Counter(p["task"] for p in pairs),
            stage1_parse_rate=_rate(stage1) if stage1 else None,
            stage2_total_duels=len(checks),
            stage2_parse_rate=_rate([v.parse_ok for v in checks]) if checks else None,
            stage2_swap_consistency=_rate([v.swap_consistent for v in checks])
            if checks
            else None,
            stage2_abstain_rate=_rate([v.abstained for v in checks])
            if checks
            else None,
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30
            if dev.type == "cuda"
            else 0.0,
        ),
    )
