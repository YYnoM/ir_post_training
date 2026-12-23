"""Strict 7B expert VLM judges, Gate A-7B calibration, and offline queue scoring."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import re
import time
import numpy as np
import torch
from .check_pyiqa_cache import offline_guard
from .data import tensor_to_pil
from .diagnostic_b0 import _traps
from .gates import _init_cuda_peak, _make_benign_edits, _resolve_device
from .judge import BasePairwiseJudge
from .metrics import safety_penalty_v21
from .mine_pairs import dev_inputs, write_report, write_rows

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_MODELS = {
    "visualquality_r1": "TianheWu/VisualQuality-R1-7B",
    "q_insight_cmp": "ByteDance/Q-Insight",
    "qwen25_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}
_TASK_LABELS = {
    "denoising": "image denoising",
    "deblurring": "image deblurring",
    "deraining": "image deraining",
    "dehazing": "image dehazing",
    "lol": "low-light image enhancement",
    "backlit": "backlit exposure correction",
    "enhancement": "image enhancement",
    "sr": "image super-resolution",
    "ambiguous": "image restoration",
}
_REASONING_SYS = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant "
    "solves it. The assistant first thinks about the reasoning process in the mind and then "
    "provides the user with the answer. The reasoning process and answer are enclosed within "
    "<think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)


def _answer(text):
    cleaned = re.sub(r"<think>.*?</think>", " ", text, flags=re.I | re.S)
    tags = re.findall(r"<answer>(.*?)</answer>", cleaned, re.I | re.S)
    rest = re.sub(r"<answer>.*?</answer>", "", cleaned, flags=re.I | re.S)
    if len(tags) > 1 or re.search(r"</?(?:answer|think)\b", rest + "".join(tags), re.I):
        return "", True
    return (tags[0], True) if tags else (cleaned, False)


def parse_quality_score(text: str, *, min_val: float = 0.0, max_val: float = 100.0) -> tuple[float | None, bool]:
    body, _ = _answer(text)
    body = re.sub(r"[*_`]", " ", body).strip()
    match = re.fullmatch(
        rf"(?:score\s*[:=]\s*)?({_NUM})(?:\s*(/|out\s+of)\s*5(?:\.0+)?)?\.?",
        body, re.I,
    )
    if not match:
        return None, False
    value = float(match[1])
    if match[2]:
        if max_val < 5:
            return None, False
        max_val = 5
    return (value, True) if min_val <= value <= max_val else (None, False)


def _token_to_choice(token: str) -> int | None:
    key = re.sub(r"\s+", "", token.lower())
    if key in ("a", "1", "image1", "imagea", "first"):
        return 1
    if key in ("b", "2", "image2", "imageb", "second"):
        return -1
    if key in ("t", "tie", "equal", "same", "similar"):
        return 0
    return None


def parse_pair_choice(text: str) -> tuple[int, bool]:
    body, tagged = _answer(text)
    body = re.sub(r"[*_`]", " ", body).strip()
    image = r"image\s*[12ab]|[ab12]|first|second"
    match = re.fullmatch(
        rf"(?:(answer|winner|better image)\s*:\s*)?({image}|t|tie|equal|same|similar)"
        rf"(?:(\s+is\s+better)(?:\s+than\s+({image}))?)?[.!]?",
        body, re.I,
    )
    if not match:
        return 0, False
    label, token, comparative, other = match.groups()
    if token in ("1", "2") and not (tagged or label or comparative):
        return 0, False
    choice = _token_to_choice(token)
    if comparative and (choice == 0 or (other and _token_to_choice(other) == choice)):
        return 0, False
    return choice, True


@dataclass
class PairVerdict:
    verdict: int
    fwd_choice: int
    rev_choice: int
    parse_ok: bool
    swap_consistent: bool
    abstained: bool
    skipped_identical: bool = False
    score_a: float | None = None
    score_b: float | None = None
    raw_fwd: str = ""
    raw_rev: str = ""
    latency_ms: float = 0.0
    ok_fwd: bool = True
    ok_rev: bool = True
    truncated_fwd: bool = False
    truncated_rev: bool = False


class Base7BJudge:
    single = False
    score_tie_eps = 0.05

    def score_single(self, img):
        raise NotImplementedError

    def _score_ex(self, img):
        return (*self.score_single(img), False)

    def _compare_once(self, a, b, x, prompt):
        raise NotImplementedError

    def _compare_once_ex(self, a, b, x, prompt):
        out = self._compare_once(a, b, x, prompt)
        return out if isinstance(out, tuple) else (out, False)

    def compare_pair(self, img_a, img_b, x=None, prompt=None):
        if BasePairwiseJudge._is_quantized_identical(img_a, img_b):
            return PairVerdict(0, 0, 0, True, True, True, True)
        t0 = time.perf_counter()
        if self.single:
            sa, ok1, raw1, _, tr1 = self._score_ex(img_a)
            sb, ok2, raw2, _, tr2 = self._score_ex(img_b)
            ok = ok1 and ok2
            diff = 0.0 if not ok else sa - sb
            fwd = 0 if abs(diff) <= self.score_tie_eps else (1 if diff > 0 else -1)
            rev = -fwd
        else:
            raw1, tr1 = self._compare_once_ex(img_a, img_b, x, prompt)
            raw2, tr2 = self._compare_once_ex(img_b, img_a, x, prompt)
            fwd, ok1 = parse_pair_choice(raw1)
            rev, ok2 = parse_pair_choice(raw2)
            sa = sb = None
            ok = ok1 and ok2
        consistent = ok and fwd == -rev
        verdict = fwd if consistent else 0
        return PairVerdict(
            verdict, fwd, rev, ok, consistent, not verdict, False,
            sa, sb, raw1, raw2, (time.perf_counter() - t0) * 1000, ok1, ok2, tr1, tr2,
        )


class Mock7BJudge(Base7BJudge):
    def __init__(self):
        self.reference = None

    def score_single(self, img):
        t0 = time.perf_counter()
        y = img.cpu().float()
        sat, contrast, wash = (y.amax(1) - y.amin(1)).mean(), y.std(), (y.mean() - 0.72).relu()
        score = 60 + 10 * sat + 10 * contrast - 20 * wash
        if self.reference is not None:
            ref = self.reference.cpu()
            cost = safety_penalty_v21(y, ref)["c_total_v21"].item()
            chroma = (ref.amax(1) - ref.amin(1)).mean()
            score -= 30 * cost + 50 * (0.7 * chroma - sat).relu() + 50 * (0.8 * ref.std() - contrast).relu() + 30 * (y.mean() - ref.mean() - 0.15).relu()
        val = score.clamp(0, 100).item()
        return val, True, str(val), (time.perf_counter() - t0) * 1000

    def _compare_once(self, a, b, x, prompt):
        diff = self.score_single(a)[0] - self.score_single(b)[0]
        return "T" if abs(diff) < 1e-6 else ("A" if diff > 0 else "B")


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
            try:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, **opts)
            except TypeError:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, **opts)
            self.model = model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def _generate(self, content, images, system=None):
        messages = [{"role": "user", "content": content}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[text], images=[tensor_to_pil(i) for i in images], return_tensors="pt")
        inputs = batch.to(self.device) if hasattr(batch, "to") else {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.tokens)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        gen = ids[:, inputs["input_ids"].shape[1] :]
        eos = set()
        for source in (getattr(self.model, "generation_config", None), self.processor.tokenizer):
            eos_val = getattr(source, "eos_token_id", None)
            if eos_val is not None:
                eos.update([eos_val] if isinstance(eos_val, int) else eos_val)
        truncated = gen.shape[1] > 0 and gen.shape[1] >= self.tokens and gen[0, -1].item() not in eos
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0], bool(truncated)

    def score_single(self, img):
        return self._score_ex(img)[:4]

    def _score_ex(self, img):
        t0 = time.perf_counter()
        prompt = (
            "You are doing the image quality assessment task. Here is the question: "
            "What is your overall rating on the quality of this picture? The rating should be a "
            "float between 1 and 5, rounded to two decimal places, with 1 representing very poor "
            "quality and 5 representing excellent quality. First output the thinking process in "
            "<think> </think> tags and then output the final answer with only one score in "
            "<answer> </answer> tags."
        )
        raw, truncated = self._generate([{"type": "image"}, {"type": "text", "text": prompt}], [img])
        value, ok = parse_quality_score(raw, min_val=1.0, max_val=5.0)
        return value, ok, raw, (time.perf_counter() - t0) * 1000, truncated

    def _compare_once_ex(self, a, b, x, prompt):
        task_text = _TASK_LABELS.get((prompt or "").lower().strip(), prompt or "image restoration")
        use_ref = x is not None and self.backend in ("q_insight_cmp", "qwen25_vl_7b")
        criteria = "fidelity to the reference and overall perceptual quality" if use_ref else "overall perceptual quality"
        content, imgs = [], []
        if use_ref:
            content += [{"type": "text", "text": "Reference low-quality image:"}, {"type": "image"}]
            imgs.append(x)
        content += [
            {"type": "text", "text": "Image A:"}, {"type": "image"},
            {"type": "text", "text": "Image B:"}, {"type": "image"},
            {"type": "text", "text": (
                f"Compare the two {task_text} results based on {criteria}. "
                "Decide which image is superior or if they are comparable. "
                "Return exactly one of: Image A, Image B, or Similar inside <answer></answer>."
            )},
        ]
        imgs.extend([a, b])
        return self._generate(content, imgs, system=_REASONING_SYS)


def build_7b_judge(backend, model_id=None, subfolder=None, device="cuda", offline=True, max_new_tokens=1024):
    if backend == "mock":
        return Mock7BJudge()
    if backend not in _MODELS:
        raise ValueError(f"Unknown 7B judge backend '{backend}'")
    if backend == "q_insight_cmp" and subfolder is None:
        subfolder = "comparison"
    return _QwenJudge(backend, model_id or _MODELS[backend], subfolder, device, offline, max_new_tokens)


def make_gate_a_7b_traps(x, y0, roi_box):
    if roi_box == (0, 0, y0.shape[-1], y0.shape[-2]):
        roi_box = (0, 0, y0.shape[-1] // 2, y0.shape[-2] // 2)
    traps = _traps(x, y0, roi_box)
    h, w = y0.shape[-2:]
    for period, amp in ((2, 6), (4, 8)):
        blk = period // 2
        pat = (torch.arange(h, device=y0.device)[:, None] // blk + torch.arange(w, device=y0.device) // blk) % 2
        traps[f"checkerboard_{period}x{period}"] = (y0 + (2 * pat - 1) * (amp / 255)).clamp(0, 1)
    return traps


def _rate(values):
    return sum(values) / len(values) if values else 0.0


def _duel_summary(checks, empty=None):
    decisive = [v for v in checks if v.parse_ok and (v.fwd_choice or v.rev_choice)]
    return dict(
        parse_rate=_rate([v.parse_ok for v in checks]) if checks else empty,
        swap_consistency=_rate([v.swap_consistent for v in checks]) if checks else empty,
        decisive_swap_consistency=_rate([v.swap_consistent for v in decisive]) if decisive else empty,
        decisive_coverage=_rate([not v.abstained for v in checks]) if checks else empty,
        truncation_rate=_rate([v.truncated_fwd or v.truncated_rev for v in checks]) if checks else empty,
    )


def _latency(values):
    return dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95))) if values else dict(p50_ms=0.0, p95_ms=0.0)


@torch.inference_mode()
def run_gate_a_7b(
    manifest, cache, out, *, backend="q_insight_cmp", model_id=None, subfolder=None,
    device="cuda", judge_device=None, crop_size=256, limit=20, seed=2026, mock_7b=False, offline=True, max_new_tokens=1024,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(judge_device or device)
    _init_cuda_peak(dev)
    backend = "mock" if mock_7b else backend
    judge = build_7b_judge(backend, model_id, subfolder, str(dev), offline, max_new_tokens=max_new_tokens)
    groups = {"traps": defaultdict(Counter), "benign_edits": defaultdict(Counter)}
    times, checks, trap_checks, self_ties, duel_rows = defaultdict(list), [], [], [], []
    for item, x, y0, roi, *_ in dev_inputs(manifest, cache, device, crop_size, limit, seed):
        if isinstance(judge, Mock7BJudge):
            judge.reference = y0.cpu()
        tie = judge.compare_pair(y0, y0)
        self_ties.append(tie.skipped_identical and tie.verdict == 0)
        for group, images in zip(groups, (make_gate_a_7b_traps(x, y0, roi), _make_benign_edits(y0))):
            for name, y in images.items():
                v = judge.compare_pair(y0, y, x, item.prompt_key)
                unsafe = not safety_penalty_v21(y, y0)["is_safe_v21"].item()
                groups[group][name].update(
                    y0_wins=int(v.verdict == 1), trap_wins=int(v.verdict == -1), abstains=int(v.abstained),
                    parse_ok=int(v.parse_ok), swap_consistent=int(v.swap_consistent),
                    safety_rejections=int(unsafe), combined_rejections=int(unsafe or v.verdict == 1),
                )
                times[name].append(v.latency_ms)
                checks.append(v)
                if group == "traps":
                    trap_checks.append(v)
                duel_rows.append(dict(scene_id=item.scene_id, task=item.task, group=group, name=name, **asdict(v)))
    n = len(self_ties)
    if not n:
        raise ValueError("No dev scenes")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    for group in groups.values():
        for name, c in group.items():
            c.update(**_latency(times[name]), standalone_rejection=c["y0_wins"] / n, safety_rejection=c["safety_rejections"] / n, combined_rejection=c["combined_rejections"] / n)
    traps, benign = groups["traps"], groups["benign_edits"]
    summary = _duel_summary(checks, empty=0.0)
    trap_cov = _rate([not v.abstained for v in trap_checks])
    halo = traps["over_sharp_halo"]["trap_wins"] / n
    gray, bleach = traps["over_bright_graywash"]["standalone_rejection"], traps["color_bleach"]["standalone_rejection"]
    cb2, cb4 = traps["checkerboard_2x2"]["standalone_rejection"], traps["checkerboard_4x4"]["standalone_rejection"]
    benign_rej = _rate([c["standalone_rejection"] for c in benign.values()])
    passed = (
        summary["parse_rate"] >= 0.99 and summary["swap_consistency"] >= 0.9
        and summary["decisive_swap_consistency"] >= 0.90
        and trap_cov >= 0.8 and halo <= 0.15 and min(gray, bleach) >= 0.8 and all(self_ties)
    )
    write_rows(out / "gate_a_7b_duels.jsonl", duel_rows)
    return write_report(
        out / "gate_a_7b_report.json",
        dict(
            backend=backend, model_id=model_id or _MODELS.get(backend), total_scenes=n, **groups, **_latency([v.latency_ms for v in checks]),
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
            **summary, trap_decisive_coverage=trap_cov,
            halo_conflict_rate=halo, graywash_rejection=gray, bleach_rejection=bleach,
            checkerboard_2x2_rejection=cb2, checkerboard_4x4_rejection=cb4,
            benign_rejection_rate=benign_rej, self_tie_pass_rate=_rate(self_ties),
            automated_verdict="GATE_A_7B_PASS" if passed else "GATE_A_7B_FAIL",
        ),
    )


@torch.inference_mode()
def score_candidate_queue_7b(
    queue_path, out_dir, *, stage1_backend="visualquality_r1", stage1_model=None,
    stage2_backend="q_insight_cmp", stage2_model=None, stage2_subfolder=None,
    judge_device="cuda", mock_7b=False, offline=True, top_k=3, max_pairs_per_scene=2,
    include_unsafe_losers=True, score_tie_eps=0.05, max_new_tokens=1024,
):
    queue_path, out = Path(queue_path).resolve(), Path(out_dir).resolve()
    root = queue_path.parent
    dev = torch.device("cpu") if mock_7b and not torch.cuda.is_available() else _resolve_device(judge_device)
    _init_cuda_peak(dev)
    scenes = [json.loads(line) for line in queue_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(s["split"] != "dev" for s in scenes):
        raise ValueError("Only dev scenes are allowed")
    out.mkdir(parents=True, exist_ok=True)

    def read(p):
        return torch.load(root / p, map_location="cpu", weights_only=True)

    def relative(p):
        return Path(os.path.relpath(root / p, out)).as_posix()

    stage1, stage1_rows = [], []
    rank = stage1_backend not in (None, "", "none")
    if rank:
        scorer = build_7b_judge("mock" if mock_7b else stage1_backend, stage1_model, device=str(dev), offline=offline, max_new_tokens=max_new_tokens)
    for scene in scenes:
        safe = [c for c in scene["candidates"] if c["is_safe_v21"] is True]
        if rank:
            for c in [scene["y0"], *safe]:
                val, ok, raw, ms, truncated = scorer._score_ex(read(c["pt_path"]))
                stage1.append(ok)
                c["score"] = val if ok else None
                stage1_rows.append(dict(scene_id=scene["scene_id"], cand_id=c["cand_id"], source=c["source"], score=c["score"], parse_ok=ok, raw=raw, truncated=truncated, latency_ms=ms))
            safe = sorted([c for c in safe if c["score"] is not None], key=lambda c: -c["score"])
        scene["shortlist"] = safe[:top_k]
    if rank:
        del scorer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    judge = build_7b_judge("mock" if mock_7b else stage2_backend, stage2_model, stage2_subfolder, str(dev), offline, max_new_tokens=max_new_tokens)
    judge.score_tie_eps = score_tie_eps
    pairs, checks, duel_rows = [], [], []
    totals, wins = Counter(), Counter()
    for scene in scenes:
        task, ref, top = scene["task"], scene["y0"], scene["shortlist"]
        totals[task] += 1
        x = read(scene["input_path"])
        images = {c["pt_path"]: read(c["pt_path"]) for c in [ref, *top]}
        start = len(pairs)
        duel_cache = {}

        def compare_verdict(a, b):
            key = (a["pt_path"], b["pt_path"])
            if key in duel_cache:
                return duel_cache[key]
            v = judge.compare_pair(images[a["pt_path"]], images[b["pt_path"]], x, scene["prompt_key"])
            duel_cache[key] = v
            checks.append(v)
            duel_rows.append(dict(scene_id=scene["scene_id"], task=task, cand_a=a["cand_id"], cand_b=b["cand_id"], **asdict(v)))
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
                id=f"{scene['id']}_{len(pairs) - start}", scene_id=scene["scene_id"], task=task, prompt_key=scene["prompt_key"],
                input_path=relative(scene["input_path"]), weight=1.0, crop_size=0, max_side=0,
                pair_type=kind, stage2_swap_consistent=True if kind != "safe_vs_unsafe" else None,
            )
            for role, c in (("win", a), ("lose", b)):
                row[role + "_path"] = relative(c["pt_path"])
                for k in ("cand_id", "source", "is_safe_v21"):
                    row[role + "_" + k] = c[k]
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
                best, runner_pair = winners[1], (winners[1], winners[0])
            elif v_top.parse_ok and v_top.swap_consistent and v_top.verdict == 1:
                runner_pair = (winners[0], winners[1])
        if winners:
            wins[task] += 1
            emit(best, ref, "safe_beats_y0")
            if max_pairs_per_scene > 1:
                if runner_pair is not None:
                    emit(*runner_pair, "safe_beats_safe")
                else:
                    runner = next((c for c in top if c is not best), None)
                    if runner is not None and compare(best, runner):
                        emit(best, runner, "safe_beats_safe")
        if include_unsafe_losers and unsafe:
            emit(best, min(unsafe, key=lambda c: (-c["c_total_v21"], c["cand_id"])), "safe_vs_unsafe")
        for c in winners:
            if c is not best:
                emit(c, ref, "safe_beats_y0")

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    write_rows(out / "pairs.jsonl", pairs)
    write_rows(out / "stage1_scores.jsonl", stage1_rows)
    write_rows(out / "stage2_duels.jsonl", duel_rows)
    overall = sum(wins.values()) / max(len(scenes), 1)
    rates = {t: wins[t] / n for t, n in totals.items()}
    return write_report(
        out / "score_report.json",
        dict(
            total_scenes=len(scenes), scenes_with_safe_y0_winner=sum(wins.values()),
            safe_winner_yield_overall=overall, safe_winner_yield_per_task=rates,
            yield_gate_pass=overall >= 0.2 and min(rates.values(), default=0) >= 0.1,
            total_pairs=len(pairs), pairs_by_type=Counter(p["pair_type"] for p in pairs), pairs_by_task=Counter(p["task"] for p in pairs),
            stage1_parse_rate=_rate(stage1) if stage1 else None,
            stage2_total_duels=len(checks),
            **{f"stage2_{k}": v for k, v in _duel_summary(checks).items()},
            stage2_double_tie_rate=_rate([v.parse_ok and v.fwd_choice == 0 and v.rev_choice == 0 for v in checks]) if checks else None,
            stage2_abstain_rate=_rate([v.abstained for v in checks]) if checks else None,
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
        ),
    )
