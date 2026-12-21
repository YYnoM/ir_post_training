"""Official Qwen2.5-VL-3B-Instruct pairwise judge, shared-plan ROI bank, and MockJudge.

Implements Codex Round-2 VLM requirements:
  - Official HF AutoProcessor only in Phase 1 (zero custom GPU image processor).
  - Supports BOTH 'packed' (single 504x364 2-row Diff-Zoom canvas, 234 visual tokens)
    and 'multi' (separate Input/A/B images) modes for honest benchmarking & calibration.
  - Deterministic input-fixed 3-box ROI bank B*(x) shared across all duels of an image.
  - 7 fixed short prompts (36-46 tokens) + call-neutral directional/naturalness mixture.
  - Single-token A/B/T boundary verification, stable FP32 log-sum-exp restricted probs,
    full-vocabulary w_mass gate, exact swap antisymmetry m(B, A) == -m(A, B), m(A, A) == 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from .data import tensor_to_pil
from .metrics import r_target_reward, safety_penalty
from .pixels import rgb_to_ycbcr

# Exact 7 short prompts (never multiply quality prompts by sign(u_d) == -1!)
PROMPTS: Dict[str, str] = {
    "qual": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) looks more "
        "natural and cleaner, with better detail and fewer noise, halo, blur, or color "
        "artifacts? Reply only A, B, or T."
    ),
    "clean_+": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) removes noise "
        "and clutter more cleanly while keeping natural detail without plastic "
        "over-smoothing or artifacts? Reply only A, B, or T."
    ),
    "clean_-": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) better "
        "preserves fine natural micro-texture and crisp edges without looking overly "
        "smoothed or waxy, while avoiding harsh artifacts? Reply only A, B, or T."
    ),
    "exp_+": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) reveals dark "
        "shadow details more clearly and looks pleasantly brighter without washed-out "
        "gray haze or blown highlights? Reply only A, B, or T."
    ),
    "exp_-": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) has richer "
        "shadow depth, cleaner contrast, and better highlight control without looking "
        "muddy, flat, or crushed to black? Reply only A, B, or T."
    ),
    "atm_+": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) better "
        "preserves the Input's natural ambient lighting color and mood while staying "
        "clean, sharp, and free of artifacts? Reply only A, B, or T."
    ),
    "atm_-": (
        "Top: Input, A, B; bottom: matched crops. Which candidate (A or B) removes murky "
        "color cast for cleaner, more neutral white balance while keeping natural object "
        "colors and avoiding gray desaturation? Reply only A, B, or T."
    ),
}


def get_prompt(prompt_key: str, mode: str = "packed") -> str:
    prompt = PROMPTS[prompt_key]
    if mode == "packed":
        return prompt
    if mode != "multi":
        raise ValueError(f"Unknown layout {mode}")
    return ("Images 1, 2, and 3 are Input, Candidate A, and Candidate B; "
            "each image stacks the full frame above its matched crop. "
            + prompt.split("matched crops. ", 1)[1])


def prompt_key_for_u(
    u: Sequence[float],
    p_dir: float = 0.7,
    rng: Optional[np.random.Generator] = None,
    force_directional: bool = False,
) -> str:
    """Without rng use deterministic argmax. Pass rng for the stochastic p_dir mixture."""
    axes = ("clean", "exp", "atm")
    mags = np.array([abs(float(u[0])), abs(float(u[1])), abs(float(u[2]))], dtype=np.float64)
    total = float(mags.sum())
    if total <= 1e-6:
        return "qual"
    if not force_directional and rng is not None:
        r = float(rng.random())
        if r >= p_dir:
            return "qual"
    probs = mags / total
    idx = int(rng.choice(3, p=probs)) if rng is not None else int(np.argmax(mags))
    sign = "+" if float(u[idx]) >= 0.0 else "-"
    return f"{axes[idx]}_{sign}"


def compute_input_fixed_roi_bank(
    x: torch.Tensor,
    y0: torch.Tensor,
    roi_size: int = 84,
) -> List[Tuple[int, int, int, int]]:
    """Deterministic 3-box input-fixed ROI bank B*(x) = [(x0, y0, x1, y1), ...].

    Boxes:
      0: maximum frozen residual |y0 - x|
      1: darkest non-clipped shadow region in x
      2: highest local texture/gradient region in y0
    Strictly independent of candidate actions so all duels in a step share one fixed crop.
    """
    _, _, H, W = x.shape
    ch = max(1, min(roi_size, H // 2 if H >= 64 else H))
    cw = max(1, min(roi_size, W // 2 if W >= 64 else W))

    def best_box(score_map: torch.Tensor) -> Tuple[int, int, int, int]:
        # score_map: (1, 1, H, W)
        if H == ch and W == cw:
            return (0, 0, W, H)
        pooled = F.avg_pool2d(score_map, kernel_size=(ch, cw), stride=1)
        flat_idx = int(pooled.reshape(-1).argmax().item())
        pw = pooled.shape[-1]
        ty = flat_idx // pw
        tx = flat_idx % pw
        return (tx, ty, tx + cw, ty + ch)

    xc = x.float().clamp(0.0, 1.0)
    y0c = y0.float().clamp(0.0, 1.0)

    # Box 0: max frozen residual
    res_map = (y0c - xc).abs().mean(dim=1, keepdim=True)
    b_res = best_box(res_map)

    # Box 1: darkest non-clipped shadow region (prefer Y in [0.02, 0.25])
    yx, _, _ = rgb_to_ycbcr(xc)
    shadow_score = (1.0 - yx) * (yx > 0.015).float()
    b_dark = best_box(shadow_score)

    # Box 2: highest local gradient texture in y0
    yy, _, _ = rgb_to_ycbcr(y0c)
    gx = F.pad(yy[:, :, :, 1:] - yy[:, :, :, :-1], (0, 1, 0, 0), mode="replicate").abs() if yy.shape[-1] > 1 else torch.zeros_like(yy)
    gy = F.pad(yy[:, :, 1:, :] - yy[:, :, :-1, :], (0, 0, 0, 1), mode="replicate").abs() if yy.shape[-2] > 1 else torch.zeros_like(yy)
    b_tex = best_box(gx + gy)

    return [b_res, b_dark, b_tex]


def build_diff_zoom_canvas(
    x: torch.Tensor,
    cand_a: torch.Tensor,
    cand_b: torch.Tensor,
    roi_box: Tuple[int, int, int, int],
    canvas_w: int = 504,
    canvas_h: int = 364,
    draw_roi_outline: bool = False,
) -> Image.Image:
    """Build 28-px aligned 2-row Diff-Zoom canvas: top [Input|A|B], bottom [ROI crops].

    Note: draw_roi_outline defaults to False during VLM judging so red borders are never
    misread as image artifacts; set True only for human inspection boards.
    """
    panel_w = canvas_w // 3
    panel_h = canvas_h // 2
    x0, y0, x1, y1 = roi_box

    imgs = [tensor_to_pil(x), tensor_to_pil(cand_a), tensor_to_pil(cand_b)]
    canvas = Image.new("RGB", (panel_w * 3, panel_h * 2), (0, 0, 0))

    for col, im in enumerate(imgs):
        full_panel = im.resize((panel_w, panel_h), Image.BICUBIC)
        if draw_roi_outline:
            sx = panel_w / float(im.width)
            sy = panel_h / float(im.height)
            draw = ImageDraw.Draw(full_panel)
            draw.rectangle(
                [int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy))],
                outline=(255, 48, 48),
                width=2,
            )
        crop = im.crop((x0, y0, x1, y1)).resize((panel_w, panel_h), Image.NEAREST)
        canvas.paste(full_panel, (col * panel_w, 0))
        canvas.paste(crop, (col * panel_w, panel_h))
    return canvas


def build_multi_images(
    x: torch.Tensor,
    cand_a: torch.Tensor,
    cand_b: torch.Tensor,
    roi_box: Tuple[int, int, int, int],
    panel_size: int = 252,
) -> List[Image.Image]:
    """Build separate Input, A, B images (28-aligned) for multi-image VLM mode comparison."""
    x0, y0, x1, y1 = roi_box
    out = []
    for t in (x, cand_a, cand_b):
        im = tensor_to_pil(t)
        top = im.resize((panel_size, panel_size), Image.BICUBIC)
        bot = im.crop((x0, y0, x1, y1)).resize((panel_size, panel_size), Image.NEAREST)
        stacked = Image.new("RGB", (panel_size, panel_size * 2))
        stacked.paste(top, (0, 0))
        stacked.paste(bot, (0, panel_size))
        out.append(stacked)
    return out


def compute_swap_antisymmetric_margin(
    logits_fwd: torch.Tensor,
    logits_rev: torch.Tensor,
    token_ids: Tuple[int, int, int],
    tau_low: float = 0.50,
    tau_high: float = 0.85,
    tie_thresh: float = 0.05,
) -> Dict[str, float]:
    """Stable FP32 swap-antisymmetric margin with full-vocab mass gate.

    Guarantees exact m(B, A) == -m(A, B) and m(A, A) == 0 without dividing by underflowed mass.
    """
    id_a, id_b, id_t = token_ids
    idx = torch.tensor([id_a, id_b, id_t], device=logits_fwd.device, dtype=torch.long)

    def side(logits: torch.Tensor) -> Tuple[float, float, float, float]:
        z = logits.float().reshape(-1)
        log_p_full = F.log_softmax(z, dim=-1)
        w_mass = float(torch.exp(log_p_full[idx]).sum().item())
        # Stable restricted probabilities via log_softmax on [A, B, T] directly
        q = F.softmax(z[idx], dim=-1)
        qa, qb, qt = float(q[0].item()), float(q[1].item()), float(q[2].item())
        return qa, qb, qt, w_mass

    qa1, qb1, qt1, w1 = side(logits_fwd)
    qa2, qb2, qt2, w2 = side(logits_rev)

    s_fwd = qa1 - qb1
    s_rev = qb2 - qa2  # reversed order: B in slot 2 corresponds to original A
    m_raw = 0.5 * (s_fwd + s_rev)
    w_pair = min(w1, w2)
    denom = max(1e-6, tau_high - tau_low)
    g_mass = max(0.0, min(1.0, (w_pair - tau_low) / denom))
    m_vlm = g_mass * m_raw

    # Swap order consistency: both directions agree on winner (excluding ties)
    fwd_sign = 1 if s_fwd > tie_thresh else (-1 if s_fwd < -tie_thresh else 0)
    rev_sign = 1 if s_rev > tie_thresh else (-1 if s_rev < -tie_thresh else 0)
    raw_decisive = bool(fwd_sign or rev_sign)
    consistent = fwd_sign == rev_sign
    abstained = g_mass <= 0 or w_pair < tau_low
    decisive = abs(m_vlm) > tie_thresh and not abstained

    return {
        "m_vlm": float(m_vlm),
        "m_raw": float(m_raw),
        "s_fwd": float(s_fwd),
        "s_rev": float(s_rev),
        "q_tie": float(0.5 * (qt1 + qt2)),
        "w_mass_fwd": float(w1),
        "w_mass_rev": float(w2),
        "w_pair": float(w_pair),
        "g_mass": float(g_mass),
        "pos_bias_raw": float(0.5 * ((qa1 - qb1) + (qa2 - qb2))),  # >0 means prefers left slot A
        "raw_decisive": float(raw_decisive),
        "abstained": float(abstained),
        "swap_consistent_raw": float(consistent),
        "decisive": float(1.0 if decisive else 0.0),
        "swap_consistent": float(1.0 if consistent else 0.0),
    }


@dataclass
class DuelRecord:
    m_vlm: float
    m_raw: float
    s_fwd: float
    s_rev: float
    q_tie: float
    w_pair: float
    pos_bias_raw: float
    decisive: bool
    swap_consistent: bool
    skipped_identical: bool
    n_visual_tokens: int = 0
    n_total_tokens: int = 0
    image_grid_thw: Optional[List[List[int]]] = None
    raw_decisive: bool = False
    abstained: bool = False


class BasePairwiseJudge:
    """Common interface for Qwen2.5-VL judge and deterministic dry-run MockJudge."""

    def __init__(self, mode: str = "packed") -> None:
        self.mode = mode
        self.total_directional_calls = 0
        self.total_skipped_identical = 0

    @staticmethod
    def _is_quantized_identical(a: torch.Tensor, b: torch.Tensor) -> bool:
        qa = (a.detach().float().clamp(0.0, 1.0) * 255.0).round()
        qb = (b.detach().float().clamp(0.0, 1.0) * 255.0).round()
        return bool(torch.equal(qa, qb))

    def duel(
        self,
        x: torch.Tensor,
        cand_a: torch.Tensor,
        cand_b: torch.Tensor,
        roi_box: Tuple[int, int, int, int],
        prompt_key: str,
        y0: Optional[torch.Tensor] = None,
    ) -> DuelRecord:
        raise NotImplementedError


class QwenVLMJudge(BasePairwiseJudge):
    """Official HuggingFace Qwen2.5-VL-3B-Instruct pairwise judge (zero custom GPU processor)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        mode: str = "packed",
        canvas_w: int = 504,
        canvas_h: int = 364,
        tau_low: float = 0.50,
        tau_high: float = 0.85,
    ) -> None:
        super().__init__(mode=mode)
        if mode not in ("packed", "multi"):
            raise ValueError(f"Unsupported judge mode '{mode}' (expected 'packed' or 'multi')")

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_id = model_id
        self.device = torch.device(device)
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.tau_low = tau_low
        self.tau_high = tau_high

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval().requires_grad_(False)
        import inspect

        self._supports_logits_to_keep = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        self.processor.tokenizer.padding_side = "left"
        self.token_ids, self.token_audit = self._verify_single_tokens()

    def _verify_single_tokens(self) -> Tuple[Tuple[int, int, int], Dict[str, object]]:
        tok = self.processor.tokenizer
        ids = {}
        for ch in ("A", "B", "T"):
            enc = tok.encode(ch, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"Token '{ch}' did not map to a single token: {enc}")
            ids[ch] = int(enc[0])
        ws_ids = {f"_{ch}": tok.encode(f" {ch}", add_special_tokens=False) for ch in ("A", "B", "T")}
        content = [{"type": "image"} for _ in range(3 if self.mode == "multi" else 1)]
        content.append({"type": "text", "text": get_prompt("qual", self.mode)})
        rendered = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        prefix = tok.encode(rendered, add_special_tokens=False)
        boundary = {}
        for ch, token in ids.items():
            encoded = tok.encode(rendered + ch, add_special_tokens=False)
            if encoded != prefix + [token]:
                raise RuntimeError(f"Unstable assistant token boundary for {ch}")
            boundary[ch] = encoded[-1]
        return (ids["A"], ids["B"], ids["T"]), {"boundary_token_ids": boundary, "single_token_ids": ids, "leading_space_ids": ws_ids}

    @torch.no_grad()
    def _score_batch_directions(
        self,
        images_per_sample: List[List[Image.Image]],
        prompt_text: str,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Run one forward pass for a batch of directional comparisons with use_cache=False."""
        texts = []
        flat_images: List[Image.Image] = []
        for imgs in images_per_sample:
            content = [{"type": "image"} for _ in imgs]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            flat_images.extend(imgs)

        inputs = self.processor(
            text=texts,
            images=flat_images,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        kwargs = {"logits_to_keep": 1} if self._supports_logits_to_keep else {}
        out = self.model(**inputs, use_cache=False, **kwargs)
        last_logits = out.logits[:, -1, :].float()

        grid = inputs.get("image_grid_thw")
        grid_list = grid.detach().cpu().tolist() if isinstance(grid, torch.Tensor) else None
        vis_tokens = 0
        if grid_list is not None:
            # Qwen2.5-VL 2x2 spatial merge -> (t * h * w) // 4 per image
            vis_tokens = int(sum((int(g[0]) * int(g[1]) * int(g[2])) // 4 for g in grid_list) // max(1, len(texts)))

        meta = {
            "n_visual_tokens_per_dir": vis_tokens,
            "n_total_tokens_per_dir": int(inputs["input_ids"].shape[1]),
            "image_grid_thw": grid_list,
        }
        self.total_directional_calls += len(texts)
        return last_logits, meta

    @torch.no_grad()
    def duel(
        self,
        x: torch.Tensor,
        cand_a: torch.Tensor,
        cand_b: torch.Tensor,
        roi_box: Tuple[int, int, int, int],
        prompt_key: str,
        y0: Optional[torch.Tensor] = None,
    ) -> DuelRecord:
        if self._is_quantized_identical(cand_a, cand_b):
            self.total_skipped_identical += 1
            return DuelRecord(
                m_vlm=0.0,
                m_raw=0.0,
                s_fwd=0.0,
                s_rev=0.0,
                q_tie=1.0,
                w_pair=1.0,
                pos_bias_raw=0.0,
                decisive=False,
                swap_consistent=True,
                skipped_identical=True,
            )

        prompt_text = get_prompt(prompt_key, self.mode)
        if self.mode == "packed":
            img_fwd = [build_diff_zoom_canvas(x, cand_a, cand_b, roi_box, self.canvas_w, self.canvas_h)]
            img_rev = [build_diff_zoom_canvas(x, cand_b, cand_a, roi_box, self.canvas_w, self.canvas_h)]
        else:
            img_fwd = build_multi_images(x, cand_a, cand_b, roi_box)
            img_rev = build_multi_images(x, cand_b, cand_a, roi_box)

        logits, meta = self._score_batch_directions([img_fwd, img_rev], prompt_text)
        res = compute_swap_antisymmetric_margin(
            logits[0],
            logits[1],
            self.token_ids,
            tau_low=self.tau_low,
            tau_high=self.tau_high,
        )
        return DuelRecord(
            m_vlm=res["m_vlm"],
            m_raw=res["m_raw"],
            s_fwd=res["s_fwd"],
            s_rev=res["s_rev"],
            q_tie=res["q_tie"],
            w_pair=res["w_pair"],
            pos_bias_raw=res["pos_bias_raw"],
            raw_decisive=bool(res["raw_decisive"]),
            abstained=bool(res["abstained"]),
            decisive=bool(res["decisive"] > 0.5),
            swap_consistent=bool(res["swap_consistent"] > 0.5),
            skipped_identical=False,
            n_visual_tokens=int(meta["n_visual_tokens_per_dir"]),
            n_total_tokens=int(meta["n_total_tokens_per_dir"]),
            image_grid_thw=meta["image_grid_thw"],
        )


class MockJudge(BasePairwiseJudge):
    """Deterministic local dry-run judge for CI/laptop smoke tests (NEVER used for scientific claims)."""

    def __init__(self, mode: str = "packed") -> None:
        super().__init__(mode=mode)

    def _utility(self, x: torch.Tensor, y: torch.Tensor, y0: torch.Tensor, prompt_key: str) -> float:
        safe = safety_penalty(y, y0)
        pen = float(safe["c_total"].item())
        if prompt_key == "qual":
            return -2.0 * pen
        axis, sign = prompt_key.split("_")
        u = [0.0, 0.0, 0.0]
        idx = {"clean": 0, "exp": 1, "atm": 2}[axis]
        u[idx] = 1.0 if sign == "+" else -1.0
        u_t = torch.tensor([u], device=y.device, dtype=torch.float32)
        rt = float(r_target_reward(y, x, y0, u_t)["r_target"].item())
        return rt - 2.0 * pen

    @torch.no_grad()
    def duel(
        self,
        x: torch.Tensor,
        cand_a: torch.Tensor,
        cand_b: torch.Tensor,
        roi_box: Tuple[int, int, int, int],
        prompt_key: str,
        y0: Optional[torch.Tensor] = None,
    ) -> DuelRecord:
        if self._is_quantized_identical(cand_a, cand_b):
            self.total_skipped_identical += 1
            return DuelRecord(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, False, True, True, 234, 340, None)
        ref = y0 if y0 is not None else x
        ua = self._utility(x, cand_a, ref, prompt_key)
        ub = self._utility(x, cand_b, ref, prompt_key)
        self.total_directional_calls += 2
        m = math.tanh(2.5 * (ua - ub))
        decisive = abs(m) > 0.05
        return DuelRecord(
            m_vlm=m,
            m_raw=m,
            s_fwd=m,
            s_rev=m,
            q_tie=max(0.0, 1.0 - abs(m)),
            w_pair=1.0,
            pos_bias_raw=0.0,
            decisive=decisive,
            raw_decisive=decisive,
            swap_consistent=True,
            skipped_identical=False,
            n_visual_tokens=234 if self.mode == "packed" else 486,
            n_total_tokens=340 if self.mode == "packed" else 600,
            image_grid_thw=[[1, 26, 36]] if self.mode == "packed" else [[1, 18, 36]] * 3,
        )
