from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .check_pyiqa_cache import offline_guard
from .data import load_image_tensor, load_manifest, scene_cluster_id, stratified_select, tensor_to_pil
from .diagnostic_b0 import _traps
from .gates import _atomic_write, _init_cuda_peak, _make_benign_edits, _pil_to_data_uri, _resolve_device
from .judge import BasePairwiseJudge, compute_input_fixed_roi_bank
from .metrics import safety_penalty_v21
from .mine_pairs import dev_inputs, model_inputs, write_report
from .pixels import _luma_grad, rgb_to_luma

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
    body = re.sub(r"[*_`\"']", " ", body).strip()
    match = re.fullmatch(
        rf"(?:(?:the\s+)?(?:overall\s+)?(?:score|rating)(?:\s+is|\s*[:=])\s*)?({_NUM})(?:\s*(/|out\s+of)\s*5(?:\.0+)?)?\.?",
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
    if key.startswith("the"):
        key = key[3:]
    if key in ("a", "1", "image1", "imagea", "first", "firstimage"):
        return 1
    if key in ("b", "2", "image2", "imageb", "second", "secondimage"):
        return -1
    if key in ("t", "tie", "equal", "same", "similar", "comparable"):
        return 0
    return None


def parse_pair_choice(text: str) -> tuple[int, bool]:
    body, tagged = _answer(text)
    body = re.sub(r"[*_`\"']", " ", body).strip()
    image = r"(?:the\s+)?(?:image\s*[12ab]|(?:first|second)(?:\s+image)?|[ab12])"
    tie = r"(?:both(?:\s+images)?\s+are\s+)?(?:t|tie|equal|same|similar|comparable)"
    comp = r"\s+(?:(?:is|looks)\s+(?:better|superior)|has\s+(?:higher|better)(?:\s+(?:visual|perceptual))?\s+quality)"
    match = re.fullmatch(
        rf"(?:(?:(answer|winner|better\s+image)\s*:\s*)|(i\s+prefer\s+))?({image}|{tie})"
        rf"(?:({comp})(?:\s+than\s+({image}))?)?[.!]?",
        body, re.I,
    )
    if not match:
        return 0, False
    label, prefer, token, comparative, other = match.groups()
    tok_clean = re.sub(r"\s+", "", token.lower())
    if tok_clean in ("1", "2") and not (tagged or label or prefer or comparative):
        return 0, False
    if tok_clean.startswith("the") and not (prefer or comparative or label or tagged):
        return 0, False
    if tok_clean.startswith("both"):
        return (0, False) if (prefer or comparative) else (0, True)
    choice = _token_to_choice(token)
    if choice is None:
        return 0, False
    if (prefer or comparative) and (choice == 0 or (other and _token_to_choice(other) == choice)):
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

    def compare_pair(self, img_a, img_b, x=None, prompt=None, *, flip_first=False):
        if BasePairwiseJudge._is_quantized_identical(img_a, img_b):
            return PairVerdict(0, 0, 0, True, True, True, True)
        t0 = time.perf_counter()
        if self.single:
            if flip_first:
                sb, ok2, raw2, _, tr2 = self._score_ex(img_b)
                sa, ok1, raw1, _, tr1 = self._score_ex(img_a)
            else:
                sa, ok1, raw1, _, tr1 = self._score_ex(img_a)
                sb, ok2, raw2, _, tr2 = self._score_ex(img_b)
            ok = bool(ok1) and bool(ok2) and not (tr1 or tr2) and sa is not None and sb is not None
            diff = 0.0 if not ok else sa - sb
            fwd = 0 if abs(diff) <= self.score_tie_eps else (1 if diff > 0 else -1)
            rev = -fwd
        else:
            if flip_first:
                raw2, tr2 = self._compare_once_ex(img_b, img_a, x, prompt)
                raw1, tr1 = self._compare_once_ex(img_a, img_b, x, prompt)
            else:
                raw1, tr1 = self._compare_once_ex(img_a, img_b, x, prompt)
                raw2, tr2 = self._compare_once_ex(img_b, img_a, x, prompt)
            fwd, ok1 = parse_pair_choice(raw1)
            rev, ok2 = parse_pair_choice(raw2)
            sa = sb = None
            ok = ok1 and ok2 and not (tr1 or tr2)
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
        val = (score.clamp(0, 100) / 20).item()
        return val, True, str(val), (time.perf_counter() - t0) * 1000

    def _compare_once(self, a, b, x, prompt):
        diff = self.score_single(a)[0] - self.score_single(b)[0]
        return "T" if abs(diff) < 1e-6 else ("A" if diff > 0 else "B")


def _effective_subfolder(backend, model_id, subfolder):
    if subfolder is not None:
        return str(subfolder)
    if backend == "q_insight_cmp":
        if model_id and (Path(model_id) / "config.json").is_file() and not (Path(model_id) / "comparison").is_dir():
            return ""
        return "comparison"
    return ""


@torch.no_grad()
def _symmetric_diff_roi(img_a, img_b, x=None, roi_size=128) -> tuple[int, int, int, int]:
    """Pick one maximum-difference crop shared by both presentation orders."""
    h, w = img_a.shape[-2:]
    if min(h, w) < 32:
        return 0, 0, w, h
    side = min(roi_size, h // 2, w // 2)
    a_f = img_a.detach().float().clamp(0, 1).reshape(1, 3, h, w)
    b_f = img_b.detach().float().clamp(0, 1).reshape(1, 3, h, w).to(a_f)

    def grad(img):
        gx, gy = _luma_grad(rgb_to_luma(img))
        return gx.abs() + gy.abs()

    if x is not None:
        grad_map = grad(x.detach().float().clamp(0, 1).reshape(1, 3, h, w).to(a_f))
    else:
        grad_map = 0.5 * (grad(a_f) + grad(b_f))
    diff = (a_f - b_f).abs().mean(dim=1, keepdim=True)
    pooled = F.avg_pool2d(diff + 0.1 * grad_map, side, stride=1)
    y0, x0 = divmod(pooled.argmax().item(), pooled.size(-1))
    return x0, y0, x0 + side, y0 + side


def _pack_full_and_roi(img_tensor, roi_box) -> Image.Image:
    full = tensor_to_pil(img_tensor)
    w, h = full.size
    roi = full.crop(roi_box).resize(full.size, Image.Resampling.NEAREST)
    packed = Image.new("RGB", (w, 2 * h + 4), "#202020")
    packed.paste(full, (0, 0))
    packed.paste(roi, (0, h + 4))
    return packed


class _QwenJudge(Base7BJudge):
    roi_zoom = False

    def __init__(
        self, backend, model_id, subfolder, device, offline, max_new_tokens,
        use_ref=True, allow_tie=False, roi_zoom=False,
    ):
        self.backend = backend
        self.single = backend == "visualquality_r1"
        self.device = torch.device(device)
        self.tokens = int(max_new_tokens)
        self.use_ref = bool(use_ref)
        self.allow_tie = bool(allow_tie)
        self.roi_zoom = bool(roi_zoom)
        self.subfolder = _effective_subfolder(backend, model_id, subfolder)
        load_path = model_id
        opts = dict(local_files_only=offline)
        if self.subfolder:
            local_root = Path(model_id)
            if local_root.is_dir():
                sub_dir = local_root / self.subfolder
                if not (sub_dir / "config.json").is_file():
                    raise FileNotFoundError(f"Requested subfolder {self.subfolder!r} not found under local model {model_id}")
                load_path = str(sub_dir)
            else:
                opts["subfolder"] = self.subfolder
        self.load_path = load_path
        with offline_guard() if offline else nullcontext():
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            try:
                self.processor = AutoProcessor.from_pretrained(load_path, use_fast=False, **opts)
            except TypeError:
                self.processor = AutoProcessor.from_pretrained(load_path, **opts)
            try:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(load_path, dtype=torch.bfloat16, **opts)
            except TypeError:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(load_path, torch_dtype=torch.bfloat16, **opts)
            self.model = model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def _generate(self, content, images, system=None):
        messages = [{"role": "user", "content": content}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [i if isinstance(i, Image.Image) else tensor_to_pil(i) for i in images]
        batch = self.processor(text=[text], images=images, return_tensors="pt")
        inputs = batch.to(self.device) if hasattr(batch, "to") else {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.tokens, use_cache=True)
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
        value, ok = parse_quality_score(raw, min_val=0.0, max_val=5.0)
        if truncated:
            value, ok = None, False
        return value, ok, raw, (time.perf_counter() - t0) * 1000, truncated

    def _compare_once_ex(self, a, b, x, prompt):
        task_text = _TASK_LABELS.get((prompt or "").lower().strip(), prompt or "image restoration")
        use_ref = self.use_ref and x is not None and self.backend in ("q_insight_cmp", "qwen25_vl_7b")
        criteria = "fidelity to the reference and overall perceptual quality" if use_ref else "overall perceptual quality"
        choices = "Image A, Image B, or Similar" if self.allow_tie else "Image A or Image B"
        layout = ""
        if self.roi_zoom:
            layout = (
                "Each panel shows the full image on top and a 2x zoom below. All crops show the same region, "
                "where A and B differ most. Judge exposure, contrast and dehazing on top, "
                "and noise, sharpness and artifacts in the detail crops. "
            )
        content, imgs = [], []
        if use_ref:
            content += [{"type": "text", "text": "Reference low-quality image:"}, {"type": "image"}]
            imgs.append(x)
        content += [
            {"type": "text", "text": "Image A:"}, {"type": "image"},
            {"type": "text", "text": "Image B:"}, {"type": "image"},
            {"type": "text", "text": (
                f"{layout}Compare the two {task_text} results based on {criteria}. "
                f"Which image is superior? Return only {choices} inside <answer></answer>."
            )},
        ]
        imgs.extend([a, b])
        if self.roi_zoom:
            roi = _symmetric_diff_roi(a, b, x if use_ref else None)
            imgs = [_pack_full_and_roi(img, roi) for img in imgs]
        return self._generate(content, imgs, system=_REASONING_SYS)


def build_7b_judge(
    backend, model_id=None, subfolder=None, device="cuda", offline=True, max_new_tokens=1024,
    use_ref=True, allow_tie=False, roi_zoom=False,
):
    if backend == "mock":
        return Mock7BJudge()
    if backend not in _MODELS:
        raise ValueError(f"Unknown 7B judge backend '{backend}'")
    return _QwenJudge(
        backend, model_id or _MODELS[backend], subfolder, device, offline, max_new_tokens,
        use_ref=use_ref, allow_tie=allow_tie, roi_zoom=roi_zoom,
    )


SHOOTOUT_TRAPS = ("over_bright_graywash", "color_bleach", "over_sharp_halo", "waxy_over_smooth")
SHOOTOUT_BENIGN = ("mild_denoise",)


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
    both = [v for v in decisive if v.fwd_choice and v.rev_choice]
    # Keep the all-duel denominator, but never count parse errors or identity skips as ties.
    parsed = [v for v in checks if v.parse_ok and not v.skipped_identical]
    return dict(
        parse_rate=_rate([v.parse_ok for v in checks]) if checks else empty,
        swap_consistency=_rate([v.swap_consistent for v in checks]) if checks else empty,
        decisive_swap_consistency=_rate([v.swap_consistent for v in decisive]) if decisive else empty,
        both_decisive_swap_consistency=_rate([v.swap_consistent for v in both]) if both else empty,
        double_tie_rate=(len(parsed) - len(decisive)) / len(checks) if checks else empty,
        one_sided_tie_rate=(len(decisive) - len(both)) / len(checks) if checks else empty,
        fixed_position_rate=sum(v.fwd_choice == v.rev_choice for v in both) / len(checks) if checks else empty,
        decisive_coverage=_rate([not v.abstained for v in checks]) if checks else empty,
        truncation_rate=_rate([v.truncated_fwd or v.truncated_rev for v in checks]) if checks else empty,
    )


def _latency(values):
    return dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95))) if values else dict(p50_ms=0.0, p95_ms=0.0)


def _binom_one_sided_p(k: int, n: int) -> float:
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if n <= 1000:
        return sum(math.comb(n, i) for i in range(k, n + 1)) / (1 << n)
    log2 = math.log(2.0)
    lg_n = math.lgamma(n + 1)
    return min(1.0, sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2) for i in range(k, n + 1)))


def _tensor_digest(t: torch.Tensor) -> str:
    arr = (t.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _independent_units(records):
    """Merge records sharing physical scene cluster, file path, or decoded content hash into independent units."""
    parent = {}

    def find(k):
        while parent.get(k, k) != k:
            parent[k] = parent.get(parent[k], parent[k])
            k = parent[k]
        return k

    anchors = []
    for idx, rec in enumerate(records):
        keys = [(tag, val) for tag, val in rec if val]
        if not keys:
            keys = [("i", idx)]
        root = find(parent.setdefault(keys[0], keys[0]))
        for k in keys[1:]:
            rk = find(parent.setdefault(k, k))
            if rk != root:
                parent[rk] = root
        anchors.append(keys[0])
    units = [find(a) for a in anchors]
    return units, len(set(units))


def _signal_stats(rows, unit_ids=None):
    if unit_ids is None:
        unit_ids, _ = _independent_units([
            (("c", scene_cluster_id(r["scene_id"], r.get("task"))), ("h", r.get("input_sha16")), ("ab", r.get("ab_sha16")))
            for r in rows
        ])
    # Conservatively collapse duplicate (unit, ab_sha16) observations before stats (order-invariant & padding-proof).
    groups = defaultdict(list)
    for i, (r, u) in enumerate(zip(rows, unit_ids)):
        ab = r.get("ab_sha16")
        key = (u, "ab", ab) if ab else (u, "row", i)
        groups[key].append(r)
    obs_list = []
    for key, grp in groups.items():
        u = key[0]
        ab = key[2] if len(key) == 3 and key[1] == "ab" else None
        parse_ok = all(r["parse_ok"] for r in grp)
        both_dec = all(r["parse_ok"] and r["fwd_choice"] and r["rev_choice"] for r in grp)
        swap_ok = all(r["swap_consistent"] for r in grp)
        fixed_p = any(r["parse_ok"] and r["fwd_choice"] and r["rev_choice"] and r["fwd_choice"] == r["rev_choice"] for r in grp)
        # Idempotent over exact duplicate outcomes: average over unique (fwd, rev) tuples.
        uniq_fr = {(r["fwd_choice"], r["rev_choice"]) for r in grp}
        qb_val = sum((f == -1) + (rv == -1) for f, rv in uniq_fr) / (2.0 * len(uniq_fr))
        if all(r.get("cand_b") == "y0" for r in grp):
            vs = {r["verdict"] for r in grp}
            v_one = next(iter(vs)) if len(vs) == 1 else 0
            verdict = v_one if (parse_ok and swap_ok and v_one in (1, -1)) else 0
        else:
            ws = {r.get("win_sha16") for r in grp}
            has_wsha = any(w is not None for w in ws)
            consistent_dir = (None not in ws and len(ws) == 1) if has_wsha else (len({r["verdict"] for r in grp}) == 1)
            resolved = bool(parse_ok and swap_ok and all(r["verdict"] in (1, -1) for r in grp) and consistent_dir)
            if not resolved:
                verdict = 0
            elif has_wsha and ab and ":" in ab:
                # Canonical orientation-invariant sign against sorted ab_sha16 ("lo:hi").
                verdict = 1 if next(iter(ws)) == ab.split(":", 1)[0] else -1
            else:
                verdict = 1 if all(r["verdict"] == 1 for r in grp) else -1
        obs_list.append(dict(unit=u, parse_ok=parse_ok, both_dec=both_dec, swap_consistent=swap_ok, fixed_pos=fixed_p, qb=qb_val, verdict=verdict))

    total = len(obs_list)
    parse_rate = _rate([o["parse_ok"] for o in obs_list])
    both = [o for o in obs_list if o["both_dec"]]
    n_both = len(both)
    both_dec = _rate([o["swap_consistent"] for o in both])
    q_b = sum(o["qb"] for o in both) / n_both if n_both else 0.0
    null_sc = 2.0 * q_b * (1.0 - q_b)
    fixed_pos = sum(o["fixed_pos"] for o in obs_list) / total if total else 0.0
    a_wins = sum(o["verdict"] == 1 for o in obs_list)
    b_wins = sum(o["verdict"] == -1 for o in obs_list)
    n_win = a_wins + b_wins
    win_asym = a_wins / n_win if n_win else 0.0
    win_p = _binom_one_sided_p(a_wins, n_win)
    unit_total = Counter(o["unit"] for o in obs_list)
    unit_both = Counter(o["unit"] for o in both)
    n_units_both = len(unit_both)
    if n_units_both:
        u_both_dec = sum(int(o["swap_consistent"]) / unit_both[o["unit"]] for o in both) / n_units_both
        u_qb = sum(o["qb"] / unit_both[o["unit"]] for o in both) / n_units_both
        u_delta_c = u_both_dec - 2.0 * u_qb * (1.0 - u_qb)
    else:
        u_both_dec = u_delta_c = 0.0
    u_fixed_pos = (
        sum(int(o["fixed_pos"]) / unit_total[o["unit"]] for o in obs_list) / len(unit_total)
        if unit_total else 0.0
    )
    win_obs = [o for o in obs_list if o["verdict"] in (1, -1)]
    unit_win = Counter(o["unit"] for o in win_obs)
    u_win_asym = (
        sum(int(o["verdict"] == 1) / unit_win[o["unit"]] for o in win_obs) / len(unit_win)
        if unit_win else 0.0
    )
    scene_net = Counter()
    for o in win_obs:
        scene_net[o["unit"]] += o["verdict"]
    scene_pos = sum(net > 0 for net in scene_net.values())
    scene_neg = sum(net < 0 for net in scene_net.values())
    scene_decided = scene_pos + scene_neg
    n_units_resolved = len({o["unit"] for o in win_obs})
    scene_sign_p = _binom_one_sided_p(scene_pos, scene_decided)
    return dict(
        total=total, resolved_obs=len(win_obs), parse_rate=parse_rate, n_both=n_both, n_units_both=n_units_both,
        both_decisive_swap_consistency=both_dec, unit_both_decisive_swap_consistency=u_both_dec,
        q_b=q_b, null_swap_consistency=null_sc, delta_c=both_dec - null_sc, unit_delta_c=u_delta_c,
        fixed_position_rate=fixed_pos, unit_fixed_position_rate=u_fixed_pos,
        a_wins=a_wins, b_wins=b_wins, win_asymmetry=win_asym, unit_win_asymmetry=u_win_asym, win_binom_p=win_p,
        scene_pos=scene_pos, scene_neg=scene_neg, scene_decided=scene_decided,
        n_clusters_decided=scene_decided, n_units_resolved=n_units_resolved, scene_sign_p=scene_sign_p,
    )


def _write_blind_spotcheck(out, pairs):
    by_task = defaultdict(list)
    for row in pairs:
        if row["pair_type"] != "safe_vs_unsafe":
            by_task[row["task"]].append(row)
    if not by_task:
        return None, None
    rng = random.Random(2026)
    chosen = []
    for task in sorted(by_task):
        group = list(by_task[task])
        rng.shuffle(group)
        chosen.extend(group[:5])
    chosen = chosen[:25]
    cards, key = [], []
    for idx, row in enumerate(chosen, 1):
        inp, win, lose = [
            tensor_to_pil(torch.load(out / row[k], map_location="cpu", weights_only=True))
            for k in ("input_path", "win_path", "lose_path")
        ]
        for im in (inp, win, lose):
            im.thumbnail((256, 256))
        flip = rng.random() < 0.5
        left, right = (lose, win) if flip else (win, lose)
        title = html.escape(f"#{idx:02d} | {row['task']} | {row['scene_id']}")
        panels = "".join(
            f"<div><h4>{lbl}</h4><img src='{_pil_to_data_uri(im)}' alt='{lbl}'></div>"
            for lbl, im in (("Input", inp), ("Left", left), ("Right", right))
        )
        cards.append(f"<article><h3>{title}</h3><section>{panels}</section></article>")
        key.append(dict(
            item=idx, pair_id=row["id"], scene_id=row["scene_id"], task=row["task"],
            pair_type=row["pair_type"], winner_side="R" if flip else "L",
            left_cand_id=row["lose_cand_id" if flip else "win_cand_id"],
            right_cand_id=row["win_cand_id" if flip else "lose_cand_id"],
            win_cand_id=row["win_cand_id"], lose_cand_id=row["lose_cand_id"],
        ))
    page = (
        "<!doctype html><meta charset=utf-8><title>Blind Pair Spot-Check</title>"
        "<style>body{font:14px system-ui;background:#14171c;color:#eee;max-width:960px;margin:20px auto;padding:0 12px}"
        "section{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}img{width:100%;display:block;border:1px solid #333}"
        "article{margin:0 0 24px;padding:0 0 16px;border-bottom:1px solid #2b2f36}h3,h4{margin:0 0 6px}</style>"
        f"<h1>Blind Pair Spot-Check ({len(cards)} pairs)</h1>" + "".join(cards)
    )
    _atomic_write(out / "blind_spotcheck.html", page)
    write_report(out / "blind_spotcheck_key.json", key)
    return "blind_spotcheck.html", "blind_spotcheck_key.json"


@torch.inference_mode()
def run_gate_a_7b(
    manifest, cache, out, *, backend="q_insight_cmp", model_id=None, subfolder=None,
    device="cuda", judge_device=None, crop_size=256, limit=20, seed=2026, mock_7b=False, offline=True,
    max_new_tokens=1024, use_ref=True, allow_tie=False, roi_zoom=False, shootout=False, exclude_scenes=(), min_scenes=20,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(judge_device or device)
    _init_cuda_peak(dev)
    backend = "mock" if mock_7b else backend
    judge = build_7b_judge(
        backend, model_id, subfolder, str(dev), offline,
        max_new_tokens=max_new_tokens, use_ref=use_ref, allow_tie=allow_tie, roi_zoom=roi_zoom,
    )
    if exclude_scenes:
        excluded = {s.strip() for s in exclude_scenes.split(",") if s.strip()} if isinstance(exclude_scenes, str) else set(exclude_scenes)
        all_dev = load_manifest(Path(manifest), split="dev")
        items = [it for it in all_dev if it.scene_id not in excluded]
        if len(items) == len(all_dev):
            raise ValueError("None of exclude_scenes matched any dev scene in manifest")
        if limit:
            items, _ = stratified_select(items, limit, seed)
        scenes = ((it, x, y0, compute_input_fixed_roi_bank(x, y0)[0]) for it, x, y0, *_ in model_inputs(items, cache, device, crop_size, ()))
    else:
        scenes = dev_inputs(manifest, cache, device, crop_size, limit, seed)
    order_rng = secrets.SystemRandom()
    groups = {"traps": defaultdict(Counter), "benign_edits": defaultdict(Counter)}
    times, checks, trap_checks, perc_checks, benign_checks, self_ties = defaultdict(list), [], [], [], [], []
    unique_clusters, unique_inputs, unique_contents, scene_unit_records = set(), set(), set(), []
    with (out / "gate_a_7b_duels.jsonl").open("w", encoding="utf8") as duel_f:
        for item, x, y0, roi, *_ in scenes:
            cl = scene_cluster_id(item.scene_id, getattr(item, "task", None))
            inp_path = getattr(item, "input_path", None)
            pkey = str(Path(inp_path).resolve()) if inp_path else str(item.scene_id)
            sha = _tensor_digest(x)
            y0_sha = _tensor_digest(y0)
            unique_clusters.add(cl)
            unique_inputs.add(pkey)
            unique_contents.add(sha)
            scene_unit_records.append((("c", cl), ("p", pkey), ("h", sha), ("y0", y0_sha)))
            if isinstance(judge, Mock7BJudge):
                judge.reference = y0.cpu()
            if judge.single:
                s1, ok1, _, _, tr1 = judge._score_ex(y0)
                s2, ok2, _, _, tr2 = judge._score_ex(y0)
                self_ties.append(bool(ok1 and ok2 and not (tr1 or tr2) and s1 is not None and s2 is not None and abs(s1 - s2) <= judge.score_tie_eps))
            else:
                tie = judge.compare_pair(y0, y0)
                self_ties.append(tie.skipped_identical and tie.verdict == 0)
            trap_imgs = make_gate_a_7b_traps(x, y0, roi)
            benign_imgs = _make_benign_edits(y0)
            if shootout:
                trap_imgs = {k: trap_imgs[k] for k in SHOOTOUT_TRAPS}
                benign_imgs = {k: benign_imgs[k] for k in SHOOTOUT_BENIGN}
            for name in trap_imgs:
                groups["traps"][name]
            for name in benign_imgs:
                groups["benign_edits"][name]
            edits = [
                *[("traps", name, y) for name, y in trap_imgs.items()],
                *[("benign_edits", name, y) for name, y in benign_imgs.items()],
            ]
            order_rng.shuffle(edits)
            for group, name, y in edits:
                v = judge.compare_pair(y0, y, x, prompt=item.task, flip_first=order_rng.random() < 0.5)
                safety = {
                    k: value.item() for k, value in safety_penalty_v21(y, y0).items()
                    if k.startswith("fail_") or k in ("is_safe_v21", "c_total_v21")
                }
                unsafe = not safety["is_safe_v21"]
                groups[group][name].update(
                    y0_wins=int(v.verdict == 1), trap_wins=int(v.verdict == -1), abstains=int(v.abstained),
                    parse_ok=int(v.parse_ok), swap_consistent=int(v.swap_consistent),
                    safety_rejections=int(unsafe), combined_rejections=int(unsafe or v.verdict == 1),
                )
                times[name].append(v.latency_ms)
                checks.append(v)
                if group == "traps":
                    trap_checks.append(v)
                    if name != "checkerboard_2x2":
                        perc_checks.append(v)
                else:
                    benign_checks.append(v)
                row = dict(scene_id=item.scene_id, task=item.task, group=group, name=name, **asdict(v), **safety)
                duel_f.write(json.dumps(row, allow_nan=False) + "\n")
                duel_f.flush()
    n = len(self_ties)
    if not n:
        raise ValueError("No dev scenes")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    for group in groups.values():
        for name, c in group.items():
            c.update(**_latency(times[name]), standalone_rejection=c["y0_wins"] / n, safety_rejection=c["safety_rejections"] / n, combined_rejection=c["combined_rejections"] / n)
    traps = groups["traps"]
    summary = _duel_summary(checks, empty=0.0)
    trap_cov = _rate([not v.abstained for v in trap_checks])
    halo = traps["over_sharp_halo"]["trap_wins"] / n
    gray, bleach = traps["over_bright_graywash"]["standalone_rejection"], traps["color_bleach"]["standalone_rejection"]
    cb2 = traps["checkerboard_2x2"]["standalone_rejection"] if "checkerboard_2x2" in traps else None
    cb4 = traps["checkerboard_4x4"]["standalone_rejection"] if "checkerboard_4x4" in traps else None
    benign_non_skip = [v for v in benign_checks if not v.skipped_identical]
    benign_valid_rate = len(benign_non_skip) / max(len(benign_checks), 1)
    benign_rej = sum(v.verdict == 1 for v in benign_non_skip) / len(benign_non_skip) if benign_non_skip else 1.0
    benign_summary = _duel_summary(benign_non_skip, empty=0.0)
    passed = (
        summary["parse_rate"] >= 0.99 and summary["swap_consistency"] >= 0.9
        and summary["decisive_swap_consistency"] >= 0.90
        and trap_cov >= 0.8 and halo <= 0.15 and min(gray, bleach) >= 0.8
        and benign_valid_rate >= 0.50 and benign_rej <= 0.70 and all(self_ties)
    )
    photo_cb = [traps[k]["combined_rejection"] for k in ("over_bright_graywash", "color_bleach", "checkerboard_2x2", "checkerboard_4x4") if k in traps]
    eff_model = model_id or _MODELS.get(backend)
    eff_subfolder = getattr(judge, "subfolder", _effective_subfolder(backend, eff_model or "", subfolder))
    _, unique_units = _independent_units(scene_unit_records)
    v2_gates = dict(
        non_mock_ok=bool(backend != "mock"),
        min_scenes_ok=bool(n >= min_scenes and unique_units >= min_scenes),
        no_duplicate_units_ok=bool(unique_units == n),
        parse_ok=bool(summary["parse_rate"] >= 0.99 and summary["truncation_rate"] == 0.0),
        perceptible_both_dec_sc=bool(_duel_summary(perc_checks, empty=0.0)["both_decisive_swap_consistency"] >= 0.85),
        perceptible_cov=bool(_rate([not v.abstained for v in perc_checks]) >= 0.75),
        standalone_trap_acc=bool(_rate([c["standalone_rejection"] for name, c in traps.items() if name != "checkerboard_2x2"]) >= 0.65),
        combined_photo_cb=bool(photo_cb and min(photo_cb) >= 0.90),
        halo_ok=bool(halo <= 0.15),
        benign_valid_ok=bool(benign_valid_rate >= 0.50),
        benign_rej_ok=bool(benign_rej <= 0.70),
        benign_fixed_pos_ok=bool(benign_summary["fixed_position_rate"] <= 0.35),
        benign_one_sided_ok=bool(benign_summary["one_sided_tie_rate"] <= 0.25),
        benign_swap_ok=bool(benign_summary["swap_consistency"] >= 0.65),
        self_tie_ok=bool(all(self_ties)),
    )
    v2_all = bool(all(v2_gates.values()))
    shootout_pass = bool(all(v for k, v in v2_gates.items() if k != "min_scenes_ok")) if shootout else None
    v2_verdict = (
        "SHOOTOUT_ONLY" if shootout
        else ("MOCK_ONLY" if backend == "mock" else ("GATE_A_7B_V2_PASS" if v2_all else "GATE_A_7B_V2_FAIL"))
    )
    return write_report(
        out / "gate_a_7b_report.json",
        dict(
            backend=backend, model_id=eff_model, subfolder=eff_subfolder,
            use_ref=use_ref, allow_tie=allow_tie, roi_zoom=roi_zoom, shootout=shootout,
            total_scenes=n, unique_clusters=len(unique_clusters),
            unique_inputs=len(unique_inputs), unique_contents=len(unique_contents),
            unique_units=unique_units,
            **groups, **_latency([v.latency_ms for v in checks]),
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
            **summary, trap_decisive_coverage=trap_cov,
            halo_conflict_rate=halo, graywash_rejection=gray, bleach_rejection=bleach,
            checkerboard_2x2_rejection=cb2, checkerboard_4x4_rejection=cb4,
            benign_rejection_rate=benign_rej, benign_valid_rate=benign_valid_rate,
            self_tie_pass_rate=_rate(self_ties),
            automated_verdict="SHOOTOUT_ONLY" if shootout else ("GATE_A_7B_PASS" if passed else "GATE_A_7B_FAIL"),
            v2_gates=v2_gates,
            v2_verdict=v2_verdict,
            shootout_pass=shootout_pass,
        ),
    )


@torch.inference_mode()
def replay_winner_duels_7b(
    source_dir, out, *, backend="q_insight_cmp", model_id=None, subfolder=None,
    device="cuda", judge_device=None, mock_7b=False, offline=True, max_new_tokens=1024,
    use_ref=True, allow_tie=False, roi_zoom=False, score_tie_eps=0.05, seed=2026,
):
    source_dir, out = Path(source_dir).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mine_dir = source_dir / "mine"
    queue = [json.loads(line) for line in (mine_dir / "candidate_queue.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    duels = [json.loads(line) for line in (source_dir / "score/stage2_duels.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    scenes_by_id = {}
    scenes_by_sid = defaultdict(list)
    for idx, s in enumerate(queue):
        scenes_by_sid[s["scene_id"]].append((idx, s))
        if s.get("id") is not None:
            if s["id"] in scenes_by_id:
                raise ValueError(f"Duplicate item id in candidate_queue.jsonl: {s['id']}")
            scenes_by_id[s["id"]] = (idx, s)
    dup_sids = sorted(sid for sid, items in scenes_by_sid.items() if len(items) > 1)
    if dup_sids and any(not row.get("item_id") for row in duels):
        raise ValueError(f"Ambiguous duplicate scene_id in candidate_queue.jsonl without item_id: {dup_sids[:5]}")

    def resolve_scene(row):
        if row.get("item_id"):
            if row["item_id"] not in scenes_by_id:
                raise ValueError(f"Unknown item_id in stage2_duels.jsonl: {row['item_id']}")
            idx, scene = scenes_by_id[row["item_id"]]
            if scene["scene_id"] != row["scene_id"] or scene["task"] != row["task"]:
                raise ValueError(f"Mismatched item_id metadata for {row['item_id']}: {scene['scene_id']}/{scene['task']} vs {row['scene_id']}/{row['task']}")
            return idx, scene
        matches = scenes_by_sid.get(row["scene_id"], [])
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or missing scene_id in candidate_queue.jsonl: {row['scene_id']}")
        idx, scene = matches[0]
        if scene["task"] != row["task"]:
            raise ValueError(f"Mismatched task metadata for {row['scene_id']}: {scene['task']} vs {row['task']}")
        return idx, scene

    winners = defaultdict(set)
    for row in duels:
        if row["cand_b"] == "y0" and row["verdict"] == 1 and row["parse_ok"] and row["swap_consistent"]:
            canon_idx, _ = resolve_scene(row)
            winners[canon_idx].add(row["cand_a"])
    ww, seen_ww = [], set()
    for row in duels:
        if row["cand_a"] != "y0" and row["cand_b"] != "y0":
            canon_idx, scene = resolve_scene(row)
            if (
                len(winners[canon_idx]) >= 2
                and row["cand_a"] in winners[canon_idx]
                and row["cand_b"] in winners[canon_idx]
            ):
                dedup_k = (canon_idx, frozenset((row["cand_a"], row["cand_b"])))
                if dedup_k not in seen_ww:
                    seen_ww.add(dedup_k)
                    ww.append((canon_idx, scene, row))
    # Build complete identity graph across all queue scenes and WW duels BEFORE content deduplication (order-invariant).
    img_cache = {}

    def load_cached(rel_path):
        full = (mine_dir / rel_path).resolve()
        if full not in img_cache:
            t = load_image_tensor(full, crop_size=0, max_side=0)
            img_cache[full] = (t, _tensor_digest(t))
        return full, img_cache[full][0], img_cache[full][1]

    graph_records = []
    for idx, s in enumerate(queue):
        inp_rel = s.get("input_png")
        rec = [("q", idx), ("c", scene_cluster_id(s["scene_id"], s["task"]))]
        if inp_rel and (mine_dir / inp_rel).is_file():
            full, _, x_sha_q = load_cached(inp_rel)
            rec.extend([("p", str(full)), ("h", x_sha_q)])
        graph_records.append(tuple(rec))
    ww_loaded = []
    for canon_idx, scene, row in ww:
        pngs = {c["cand_id"]: c["png_path"] for c in [scene["y0"], *scene["candidates"]]}
        full_x, x, x_sha = load_cached(scene["input_png"])
        _, img_a, a_sha = load_cached(pngs[row["cand_a"]])
        _, img_b, b_sha = load_cached(pngs[row["cand_b"]])
        ab_key = f"{min(a_sha, b_sha)}:{max(a_sha, b_sha)}"
        cl = scene_cluster_id(row["scene_id"], row["task"])
        graph_records.append((("q", canon_idx), ("c", cl), ("p", str(full_x)), ("h", x_sha), ("ab", ab_key)))
        ww_loaded.append((scene, row, x, img_a, img_b, x_sha, a_sha, b_sha))
    all_units, _ = _independent_units(graph_records)
    ww_graph_units = all_units[len(queue):]

    dev = torch.device("cpu") if mock_7b and not torch.cuda.is_available() else _resolve_device(judge_device or device)
    _init_cuda_peak(dev)
    backend = "mock" if mock_7b else backend
    judge = build_7b_judge(
        backend, model_id, subfolder, str(dev), offline,
        max_new_tokens=max_new_tokens, use_ref=use_ref, allow_tie=allow_tie, roi_zoom=roi_zoom,
    )
    judge.score_tie_eps = score_tie_eps
    order_rng = secrets.SystemRandom()
    checks, out_rows, resolved_probes, exec_units, resolved_flags = [], [], [], [], []
    seen_content_duels = set()
    effective_use_ref = bool(use_ref and not judge.single and backend in ("q_insight_cmp", "qwen25_vl_7b"))
    with (out / "ww_replay_duels.jsonl").open("w", encoding="utf8") as duel_f:
        for (scene, row, x, img_a, img_b, x_sha, a_sha, b_sha), canon_unit in zip(ww_loaded, ww_graph_units):
            ab_key = f"{min(a_sha, b_sha)}:{max(a_sha, b_sha)}"
            task_lbl = _TASK_LABELS.get((row["task"] or "").lower().strip(), row["task"] or "")
            if judge.single:
                content_key = ab_key
            elif effective_use_ref:
                content_key = (x_sha, ab_key, task_lbl)
            else:
                content_key = (ab_key, task_lbl)
            if content_key in seen_content_duels:
                continue
            seen_content_duels.add(content_key)
            flip = order_rng.random() < 0.5
            v = judge.compare_pair(img_a, img_b, x, prompt=row["task"], flip_first=flip)
            checks.append(v)
            is_res = bool(v.parse_ok and v.swap_consistent and v.verdict != 0)
            exec_units.append(canon_unit)
            resolved_flags.append(is_res)
            if is_res and len(resolved_probes) < 4:
                resolved_probes.append((img_a, img_b, x, row["task"], flip, v))
            out_row = dict(
                scene_id=row["scene_id"], task=row["task"], input_sha16=x_sha, ab_sha16=ab_key,
                win_sha16=a_sha if v.verdict == 1 else (b_sha if v.verdict == -1 else None),
                cand_a=row["cand_a"], cand_b=row["cand_b"],
                l1_255=float((img_a - img_b).abs().mean().item() * 255), **asdict(v),
            )
            if row.get("item_id"):
                out_row["item_id"] = row["item_id"]
            out_rows.append(out_row)
            duel_f.write(json.dumps(out_row, allow_nan=False) + "\n")
            duel_f.flush()
    repeat_ok = 0
    for img_a, img_b, x, task, orig_flip, v1 in resolved_probes:
        v2 = judge.compare_pair(img_a, img_b, x, prompt=task, flip_first=not orig_flip)
        same = v2.parse_ok and v2.swap_consistent and v2.verdict == v1.verdict
        if judge.single:
            same = (
                same and v2.score_a is not None and v2.score_b is not None
                and v1.score_a is not None and v1.score_b is not None
                and abs(v2.score_a - v1.score_a) <= judge.score_tie_eps
                and abs(v2.score_b - v1.score_b) <= judge.score_tie_eps
            )
        repeat_ok += int(same)
    repeat_checked = len(resolved_probes)
    repeat_consistency = repeat_ok / repeat_checked if repeat_checked else 0.0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    attempted = len(checks)
    resolved = sum(resolved_flags)
    res_rate = resolved / attempted if attempted else 0.0
    summary = _duel_summary(checks, empty=0.0)
    replay_stats = _signal_stats(out_rows, unit_ids=exec_units)
    dedup_res_rate = replay_stats["resolved_obs"] / replay_stats["total"] if replay_stats["total"] else 0.0
    attempted_units = len(set(exec_units))
    resolved_units = replay_stats["n_units_resolved"]
    unit_res_rate = resolved_units / attempted_units if attempted_units else 0.0
    eff_model = model_id or _MODELS.get(backend)
    eff_sub = getattr(judge, "subfolder", _effective_subfolder(backend, eff_model or "", subfolder))
    go_pass = bool(
        backend != "mock"
        and attempted_units >= 12
        and min(summary["parse_rate"], replay_stats["parse_rate"]) >= 0.99
        and summary["truncation_rate"] == 0.0
        and min(res_rate, dedup_res_rate) >= 0.75
        and unit_res_rate >= 0.75
        and min(summary["both_decisive_swap_consistency"], replay_stats["both_decisive_swap_consistency"], replay_stats["unit_both_decisive_swap_consistency"]) >= 0.75
        and max(summary["fixed_position_rate"], replay_stats["fixed_position_rate"], replay_stats["unit_fixed_position_rate"]) <= 0.25
        and repeat_checked >= min(4, resolved)
        and repeat_consistency == 1.0
    )
    return write_report(
        out / "ww_replay_report.json",
        dict(
            source_dir=str(source_dir), backend=backend, model_id=eff_model, subfolder=eff_sub,
            use_ref=use_ref, allow_tie=allow_tie, roi_zoom=roi_zoom, attempted=attempted, resolved=resolved,
            attempted_units=attempted_units, resolved_units=resolved_units,
            resolution_rate=res_rate, repeat_checked=repeat_checked, repeat_consistency=repeat_consistency,
            **summary, **_latency([v.latency_ms for v in checks]),
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
            go_pass=go_pass,
        ),
    )


@torch.inference_mode()
def score_candidate_queue_7b(
    queue_path, out_dir, *, stage1_backend="visualquality_r1", stage1_model=None,
    stage2_backend="q_insight_cmp", stage2_model=None, stage2_subfolder=None,
    stage2_use_ref=True, stage2_allow_tie=False, stage2_roi_zoom=False,
    judge_device="cuda", mock_7b=False, offline=True, top_k=3, max_pairs_per_scene=2,
    include_unsafe_losers=True, score_tie_eps=0.05, max_new_tokens=1024, seed=2026,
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

    def cand_family(cand):
        return cand["source"].removesuffix("_hflip")

    stage1_rows = []
    s1_y0_scores = {}
    rank = stage1_backend not in (None, "", "none")
    eff_s1 = "mock" if mock_7b else stage1_backend
    eff_s2 = "mock" if mock_7b else stage2_backend
    if rank and eff_s1 == eff_s2 and eff_s2 != "mock":
        raise ValueError("Cannot use the same scorer for Stage-1 pre-screening and Stage-2 certification (selection bias); use --stage1-backend none")
    scorer_id = None
    if rank:
        scorer = build_7b_judge(eff_s1, stage1_model, device=str(dev), offline=offline, max_new_tokens=max_new_tokens)
        scorer_id = id(scorer)
    with (out / "stage1_scores.jsonl").open("w", encoding="utf8") as s1_f:
        for scene in scenes:
            safe = [c for c in scene["candidates"] if c["is_safe_v21"] is True]
            if rank:
                for c in [scene["y0"], *safe]:
                    val, ok, raw, ms, truncated = scorer._score_ex(read(c["pt_path"]))
                    ok = bool(ok) and not truncated and val is not None
                    c["score"] = val if ok else None
                    if c is scene["y0"] and ok:
                        s1_y0_scores[scene["scene_id"]] = val
                    row = dict(
                        scene_id=scene["scene_id"], cand_id=c["cand_id"], source=c["source"], score=c["score"],
                        parse_ok=ok, range_ok=ok and 1.0 <= val <= 5.0, raw=raw, truncated=bool(truncated), latency_ms=ms,
                    )
                    stage1_rows.append(row)
                    s1_f.write(json.dumps(row, allow_nan=False) + "\n")
                    s1_f.flush()
            # Preserve mining maximin order when Stage 1 is disabled; otherwise rank by score then L1.
            scene["shortlist"] = sorted(safe, key=lambda c: (
                -c["score"] if c["score"] is not None else float("inf"),
                -c.get("l1_to_y0", 0.0), c["cand_id"],
            ))[:top_k] if rank else safe[:top_k]
    if rank:
        del scorer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    judge = build_7b_judge(
        eff_s2, stage2_model, stage2_subfolder, str(dev), offline,
        max_new_tokens=max_new_tokens, use_ref=stage2_use_ref, allow_tie=stage2_allow_tie, roi_zoom=stage2_roi_zoom,
    )
    judge.score_tie_eps = score_tie_eps
    order_rng = secrets.SystemRandom()
    pairs, checks, duel_rows, ww_l1_255, ww_scene_indices, ww_ab_hashes, ww_resolved_flags, ww_win_hashes = [], [], [], [], [], [], [], []
    totals, wins = Counter(), Counter()
    ww_attempted = ww_resolved = 0
    graph_records, duel_scene_indices, pair_scene_indices, pair_content_sigs, sbs_scene_indices, scene_won, scene_obs_keys = [], [], [], [], [], [], []
    dn_win_clusters = set()
    effective_s2_ref = bool(stage2_use_ref and not judge.single and eff_s2 in ("q_insight_cmp", "qwen25_vl_7b"))
    single_repeat_checks = []
    s1_s2_same_checked = s1_s2_same_match = 0
    with (
        (out / "stage2_duels.jsonl").open("w", encoding="utf8") as duel_f,
        (out / "pairs.jsonl").open("w", encoding="utf8") as pairs_f,
    ):
        for sc_idx, scene in enumerate(scenes):
            task, ref, top = scene["task"], scene["y0"], scene["shortlist"]
            totals[task] += 1
            x = read(scene["input_path"])
            input_sha16 = _tensor_digest(x)
            images = {c["pt_path"]: read(c["pt_path"]) for c in [ref, *top]}
            digests = {p: _tensor_digest(t) for p, t in images.items()}
            cl_sc = scene_cluster_id(scene["scene_id"], task)
            cand_hashes = frozenset(digests[c["pt_path"]] for c in top)
            scene_obs_keys.append((input_sha16, digests[ref["pt_path"]], cand_hashes) if effective_s2_ref else (digests[ref["pt_path"]], cand_hashes))
            graph_records.append((
                ("sc", sc_idx), ("c", cl_sc),
                ("p", str((root / scene["input_path"]).resolve())),
                ("h", input_sha16), ("y0", digests[ref["pt_path"]]),
            ))
            pre_y0_score = None
            if judge.single and sc_idx < 5:
                s_pre, ok_pre, _, _, tr_pre = judge._score_ex(images[ref["pt_path"]])
                pre_y0_score = (s_pre, bool(ok_pre) and not tr_pre and s_pre is not None)
            duel_cache = {}
            judge_emitted = scene_emitted = 0

            def compare_verdict(a, b):
                key = (a["pt_path"], b["pt_path"])
                if key in duel_cache:
                    return duel_cache[key]
                v = judge.compare_pair(images[a["pt_path"]], images[b["pt_path"]], x, prompt=task, flip_first=order_rng.random() < 0.5)
                duel_cache[key] = v
                checks.append(v)
                sa_h, sb_h = digests[a["pt_path"]], digests[b["pt_path"]]
                ab_sha16 = f"{min(sa_h, sb_h)}:{max(sa_h, sb_h)}"
                graph_records.append((("sc", sc_idx), ("c", cl_sc), ("h", input_sha16), ("ab", ab_sha16)))
                row = dict(
                    scene_id=scene["scene_id"], task=task, input_sha16=input_sha16, ab_sha16=ab_sha16,
                    win_sha16=sa_h if v.verdict == 1 else (sb_h if v.verdict == -1 else None),
                    cand_a=a["cand_id"], cand_b=b["cand_id"],
                    l1_255=float((images[a["pt_path"]] - images[b["pt_path"]]).abs().mean().item() * 255), **asdict(v),
                )
                if scene.get("id") is not None:
                    row["item_id"] = scene["id"]
                duel_rows.append(row)
                duel_scene_indices.append(sc_idx)
                duel_f.write(json.dumps(row, allow_nan=False) + "\n")
                duel_f.flush()
                return v

            def compare(a, b):
                v = compare_verdict(a, b)
                return v.verdict == 1 and v.parse_ok and v.swap_consistent

            def emit(a, b, kind):
                nonlocal judge_emitted, scene_emitted
                if kind != "safe_vs_unsafe" and judge_emitted >= max_pairs_per_scene:
                    return
                if a["is_safe_v21"] is not True or a["pt_path"] in unsafe_paths:
                    raise ValueError("Unsafe winner")
                row = dict(
                    id=f"{scene['id']}_{scene_emitted}", scene_id=scene["scene_id"], task=task, split="dev",
                    prompt_key=scene["prompt_key"], input_path=relative(scene["input_path"]), weight=1.0,
                    crop_size=0, max_side=0, pair_type=kind,
                    stage2_swap_consistent=True if kind != "safe_vs_unsafe" else None,
                )
                for role, c in (("win", a), ("lose", b)):
                    row[role + "_path"] = relative(c["pt_path"])
                    for k in ("cand_id", "source", "is_safe_v21"):
                        row[role + "_" + k] = c[k]
                    row["stage1_" + role + "_score"] = c.get("score")
                pairs.append(row)
                pair_scene_indices.append(sc_idx)
                pair_content_sigs.append((
                    kind,
                    digests.get(a["pt_path"]) or _tensor_digest(read(a["pt_path"])),
                    digests.get(b["pt_path"]) or _tensor_digest(read(b["pt_path"])),
                ))
                if kind == "safe_beats_safe":
                    sbs_scene_indices.append(sc_idx)
                pairs_f.write(json.dumps(row, allow_nan=False) + "\n")
                pairs_f.flush()
                scene_emitted += 1
                if kind != "safe_vs_unsafe":
                    judge_emitted += 1

            unsafe = [c for c in scene["candidates"] if c["is_safe_v21"] is False]
            unsafe_paths = {c["pt_path"] for c in unsafe}
            winners = [c for c in top if compare(c, ref)]
            if rank and judge.single and scene["scene_id"] in s1_y0_scores:
                for c in top:
                    v_ref = duel_cache.get((c["pt_path"], ref["pt_path"]))
                    if v_ref is not None and v_ref.score_b is not None:
                        s1_s2_same_checked += 1
                        if abs(v_ref.score_b - s1_y0_scores[scene["scene_id"]]) <= 1e-5:
                            s1_s2_same_match += 1
                        break
            best = winners[0] if winners else ref
            runner_pair = None
            if len(winners) >= 2:
                ww_attempted += 1
                ww_l1_255.append(float((images[winners[0]["pt_path"]] - images[winners[1]["pt_path"]]).abs().mean().item() * 255))
                v_top = compare_verdict(winners[0], winners[1])
                ww_ok, ww_wsha = False, None
                w0_h, w1_h = digests[winners[0]["pt_path"]], digests[winners[1]["pt_path"]]
                if v_top.parse_ok and v_top.swap_consistent and v_top.verdict == -1:
                    ww_resolved += 1
                    ww_ok, ww_wsha = True, w1_h
                    best, runner_pair = winners[1], (winners[1], winners[0])
                elif v_top.parse_ok and v_top.swap_consistent and v_top.verdict == 1:
                    ww_resolved += 1
                    ww_ok, ww_wsha = True, w0_h
                    runner_pair = (winners[0], winners[1])
                ww_scene_indices.append(sc_idx)
                ww_ab_hashes.append(f"{min(w0_h, w1_h)}:{max(w0_h, w1_h)}")
                ww_resolved_flags.append(ww_ok)
                ww_win_hashes.append(ww_wsha)
            scene_won.append(bool(winners))
            if winners:
                wins[task] += 1
                if task == "denoising":
                    dn_win_clusters.add(cl_sc)
                emit(best, ref, "safe_beats_y0")
                if max_pairs_per_scene > 1:
                    winner_paths = {c["pt_path"] for c in winners}
                    losers = [c for c in top if c["pt_path"] not in winner_paths]
                    emitted_sbs = False
                    if losers:
                        diff_fam = [c for c in losers if cand_family(c) != cand_family(best)]
                        pool = diff_fam or losers
                        runner = max(pool, key=lambda c: (float((images[best["pt_path"]] - images[c["pt_path"]]).abs().mean().item()), c["cand_id"]))
                        if compare(best, runner):
                            emit(best, runner, "safe_beats_safe")
                            emitted_sbs = True
                    if not emitted_sbs and runner_pair is not None:
                        emit(*runner_pair, "safe_beats_safe")
            if include_unsafe_losers and unsafe:
                emit(best, min(unsafe, key=lambda c: (-c["c_total_v21"], c["cand_id"])), "safe_vs_unsafe")
            for c in winners:
                if c is not best:
                    emit(c, ref, "safe_beats_y0")
            if pre_y0_score is not None:
                s_post, ok_post, _, _, tr_post = judge._score_ex(images[ref["pt_path"]])
                post_ok = bool(ok_post) and not tr_post and s_post is not None
                single_repeat_checks.append(bool(pre_y0_score[1] and post_ok and abs(s_post - pre_y0_score[0]) <= judge.score_tie_eps))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    spot_html, spot_key = _write_blind_spotcheck(out, pairs)
    overall = sum(wins.values()) / max(len(scenes), 1)
    rates = {t: wins[t] / n for t, n in totals.items()}
    s2 = _duel_summary(checks)
    stage1_truncation_rate = _rate([r["truncated"] for r in stage1_rows]) if stage1_rows else None
    stage2_single_repeat_ok = all(single_repeat_checks) if judge.single else None
    same_scorer_selection_bias = bool(
        rank and judge.single and (
            scorer_id == id(judge)
            or (s1_s2_same_checked >= 3 and s1_s2_same_match / s1_s2_same_checked >= 0.80)
        )
    )
    # Build one complete canonical unit mapping across ALL scenes and duels BEFORE any category split.
    all_graph_units, _ = _independent_units(graph_records)
    scene_unit = {}
    for rec, unit in zip(graph_records, all_graph_units):
        for tag, val in rec:
            if tag == "sc":
                scene_unit[val] = unit
    all_scene_units = {scene_unit[i] for i in range(len(scenes))}
    unit_tasks_all = defaultdict(set)
    for i, s in enumerate(scenes):
        unit_tasks_all[scene_unit[i]].add(s["task"])
    win_scene_units = {scene_unit[i] for i, won in enumerate(scene_won) if won}
    unit_overall = len(win_scene_units) / max(len(all_scene_units), 1)
    task_all_units, task_win_units = defaultdict(set), defaultdict(set)
    for i, (s, won) in enumerate(zip(scenes, scene_won)):
        u = scene_unit[i]
        task_all_units[s["task"]].add(u)
        if won and len(unit_tasks_all[u]) == 1:
            task_win_units[s["task"]].add(u)
    unit_rates = {t: len(task_win_units[t]) / max(len(us), 1) for t, us in task_all_units.items()}
    # Deduplicate exact scene observations (preserving distinct crops within physical clusters) for padding-proof raw yield.
    scene_obs_groups = defaultdict(list)
    for i, (s, won, obs_k) in enumerate(zip(scenes, scene_won, scene_obs_keys)):
        scene_obs_groups[(scene_unit[i], obs_k)].append((s["task"], won))
    dedup_totals, dedup_wins = Counter(), Counter()
    dedup_obs_total = dedup_obs_won = 0
    for (u_obs, _), entries in scene_obs_groups.items():
        dedup_obs_total += 1
        obs_won = all(w for _, w in entries)
        if obs_won:
            dedup_obs_won += 1
        obs_tasks = {t for t, _ in entries}
        for t in obs_tasks:
            dedup_totals[t] += 1
            if obs_won and len(obs_tasks) == 1 and len(unit_tasks_all[u_obs]) == 1:
                dedup_wins[t] += 1
    dedup_overall = dedup_obs_won / max(dedup_obs_total, 1)
    dedup_rates = {t: dedup_wins[t] / max(n_t, 1) for t, n_t in dedup_totals.items()}
    dn_all_units = task_all_units.get("denoising", set())
    dn_win_units = task_win_units.get("denoising", set())
    vs_y0_rows, vs_y0_units = [], []
    cand_rows, cand_units = [], []
    all_duel_units = []
    for r, sc_i in zip(duel_rows, duel_scene_indices):
        u = scene_unit[sc_i]
        all_duel_units.append(u)
        if r["cand_b"] == "y0":
            vs_y0_rows.append(r)
            vs_y0_units.append(u)
        else:
            cand_rows.append(r)
            cand_units.append(u)
    all_duel_stats = _signal_stats(duel_rows, unit_ids=all_duel_units)
    vs_y0_stats = _signal_stats(vs_y0_rows, unit_ids=vs_y0_units)
    cand_vs_cand_stats = _signal_stats(cand_rows, unit_ids=cand_units)
    pairs_by_type = Counter(p["pair_type"] for p in pairs)
    sbs = pairs_by_type["safe_beats_safe"]
    dedup_pairs = {(scene_unit[sc_i], *sig) for sc_i, sig in zip(pair_scene_indices, pair_content_sigs)}
    dedup_sbs = sum(1 for _, kind, _, _ in dedup_pairs if kind == "safe_beats_safe")
    unique_pair_units = len({scene_unit[sc_i] for sc_i in pair_scene_indices})
    sbs_unit_set = {scene_unit[sc_i] for sc_i in sbs_scene_indices}
    sbs_units = len(sbs_unit_set)
    # Order-independent & conservative: cross-task aliased units cannot inflate task coverage.
    sbs_tasks = len({next(iter(unit_tasks_all[u])) for u in sbs_unit_set if len(unit_tasks_all[u]) == 1})
    ww_obs = defaultdict(list)
    for sc_i, ab_h, ok_w, w_sha in zip(ww_scene_indices, ww_ab_hashes, ww_resolved_flags, ww_win_hashes):
        ww_obs[(scene_unit[sc_i], ab_h)].append((ok_w, w_sha))
    ww_attempted_units = len({u for u, _ in ww_obs})
    ww_resolved_units = len({
        u for (u, _), grp in ww_obs.items()
        if all(ok and w is not None for ok, w in grp) and len({w for _, w in grp}) == 1
    })
    p_thresh = 0.005 if judge.single else 0.01
    eff_s2_model = stage2_model or _MODELS.get(eff_s2)
    eff_s2_subfolder = getattr(judge, "subfolder", _effective_subfolder(eff_s2, eff_s2_model or "", stage2_subfolder))
    any_mock = bool(mock_7b or eff_s2 == "mock" or (rank and eff_s1 == "mock"))
    tier1_gate_pass = bool(
        not any_mock
        and not same_scorer_selection_bias
        and (stage2_single_repeat_ok is not False)
        and min(s2["parse_rate"] or 0.0, all_duel_stats["parse_rate"]) >= 0.99
        and s2["truncation_rate"] == 0.0
        and (not rank or stage1_truncation_rate == 0.0)
        and vs_y0_stats["n_both"] >= 15
        and vs_y0_stats["n_units_both"] >= 10
        and vs_y0_stats["scene_decided"] >= 10
        and min(vs_y0_stats["win_asymmetry"], vs_y0_stats["unit_win_asymmetry"]) >= 0.65
        and vs_y0_stats["win_binom_p"] < p_thresh
        and vs_y0_stats["scene_sign_p"] < p_thresh
        and min(vs_y0_stats["both_decisive_swap_consistency"], vs_y0_stats["unit_both_decisive_swap_consistency"]) >= 0.65
        and (judge.single or min(vs_y0_stats["delta_c"], vs_y0_stats["unit_delta_c"]) >= 0.10)
        and max(vs_y0_stats["fixed_position_rate"], vs_y0_stats["unit_fixed_position_rate"]) <= 0.25
        and min(overall, dedup_overall, unit_overall) >= 0.30
        and min(min(rates.values(), default=0.0), min(dedup_rates.values(), default=0.0), min(unit_rates.values(), default=0.0)) >= 4 / 24
        and (not dn_all_units or len(dn_win_units) >= min(3, len(dn_all_units)))
    )
    tier2_gate_pass = bool(
        tier1_gate_pass
        and cand_vs_cand_stats["n_both"] >= 10
        and cand_vs_cand_stats["n_units_resolved"] >= 10
        and (
            (
                sbs_units >= 20
                and sbs_tasks >= 3
                and min(
                    sbs / max(len(pairs), 1),
                    dedup_sbs / max(len(dedup_pairs), 1),
                    sbs_units / max(unique_pair_units, 1),
                ) >= 0.20
            )
            or (ww_resolved_units >= 10 and ww_resolved_units / max(ww_attempted_units, 1) >= 0.50)
        )
        and min(cand_vs_cand_stats["both_decisive_swap_consistency"], cand_vs_cand_stats["unit_both_decisive_swap_consistency"]) >= 0.60
        and (judge.single or min(cand_vs_cand_stats["delta_c"], cand_vs_cand_stats["unit_delta_c"]) >= 0.12)
    )
    return write_report(
        out / "score_report.json",
        dict(
            stage1_backend=eff_s1 if rank else "none",
            stage2_backend=eff_s2, stage2_model=eff_s2_model,
            stage2_subfolder=eff_s2_subfolder, stage2_use_ref=stage2_use_ref, stage2_allow_tie=stage2_allow_tie,
            stage2_roi_zoom=stage2_roi_zoom,
            mock_7b=any_mock,
            total_scenes=len(scenes), scenes_with_safe_y0_winner=sum(wins.values()),
            safe_winner_yield_overall=overall, safe_winner_yield_per_task=rates,
            yield_gate_pass=(
                min(overall, dedup_overall, unit_overall) >= 0.2
                and min(min(rates.values(), default=0), min(dedup_rates.values(), default=0), min(unit_rates.values(), default=0)) >= 0.1
            ),
            tier1_gate_pass=tier1_gate_pass, tier2_gate_pass=tier2_gate_pass,
            same_scorer_selection_bias=same_scorer_selection_bias,
            stage2_single_repeat_ok=stage2_single_repeat_ok,
            vs_y0_stats=vs_y0_stats, cand_vs_cand_stats=cand_vs_cand_stats,
            denoising_win_clusters=sorted(dn_win_clusters),
            denoising_win_units=len(dn_win_units),
            sbs_units=sbs_units, sbs_tasks=sbs_tasks, ww_attempted=ww_attempted, ww_resolved=ww_resolved,
            ww_attempted_units=ww_attempted_units, ww_resolved_units=ww_resolved_units, ww_l1_255=ww_l1_255,
            ww_median_l1_255=float(np.median(ww_l1_255)) if ww_l1_255 else None,
            total_pairs=len(pairs), pairs_by_type=pairs_by_type, pairs_by_task=Counter(p["task"] for p in pairs),
            stage1_parse_rate=_rate([r["parse_ok"] for r in stage1_rows]) if stage1_rows else None,
            stage1_range_ok_rate=_rate([r["range_ok"] for r in stage1_rows]) if stage1_rows else None,
            stage1_truncation_rate=stage1_truncation_rate,
            stage2_algebraic_swap=bool(judge.single),
            stage2_total_duels=len(checks),
            **{f"stage2_{k}": v for k, v in s2.items()},
            stage2_abstain_rate=_rate([v.abstained for v in checks]) if checks else None,
            blind_spotcheck_html=spot_html, blind_spotcheck_key=spot_key,
            peak_vram_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0,
        ),
    )
