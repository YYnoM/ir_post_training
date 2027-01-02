# ParetoSteer: Safety-Constrained LoRA Post-Training & Risk-Aware Routing for All-in-One Image Restoration

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Post-training, native-resolution ID/OOD evaluation, and split-conformal risk-aware routing built on top of a frozen all-in-one image restoration backbone ([InstructIR-7d](https://github.com/mv-lab/InstructIR)).

---

## Core Components

1. **Zero-Initialized LoRA & Composition (`lora.py`)** — Injects rank-decomposed LoRA adapters into `1x1` projections of `middle_blks`, `decoders`, and `dec_cond` inside a frozen `InstructIR-7d` backbone (~1.73% trainable parameters at `rank=8`), with exact zero-init identity, multi-rank linear `ΔW` composition (`compose_lora_backbone`), and rank-wise preference gating (`PreferenceLoRAGate`).
2. **Safety v2.1 Barrier & Closed-Form PSNR Cap (`metrics.py`)** — Differentiable reference-anchored guardrails (`C_struct`, `C_loc`, `C_halo`, `C_clip`, `C_oob`, `C_checker`, `C_photo`) plus exact per-image closed-form strength cap `exact_psnr_strength_cap(y0, y_cand, gt, delta_db)`.
3. **LoRA Post-Training (`losses.py`, `train_lora.py`)** — Supports 4-axis physical / LIQE exploration (`train-lora-light`: `liqe`, `clean`, `contrast`, `dehaze_vivid`, `shadow_lift`) and offline safety-constrained preference optimization (`train-lora-pref`: `rwr`, `margin`, `sc_dpo`, `sc_dpo_win`).
4. **Native-Resolution ID/OOD Evaluation (`eval_paired.py`, `eval_adapters.py`)** — Sweeps continuous interpolation strengths `s ∈ [0, 1]` on native-resolution paired/unpaired benchmarks (with optional overlap-tile inference, RGB/Y-channel PSNR & SSIM, exact `s_max`, Safety v2.1, pixel-SHA256 anti-leakage checks, and candidate export).
5. **Risk-Aware Two-Stage Routing & Split Conformal Calibration (`route_data.py`, `route_cache.py`, `router.py`, `route_eval.py`)** — Anti-leakage dataset auditing (pixel-SHA256 + D4 pHash near-duplicate clustering), atomic sharded feature/label caching, 3-seed two-stage routing, scene-level split conformal calibration, and scene-clustered bootstrap evaluation.

---

## Repository Structure

```text
ir_post_training/
├── InstructIR/                     # Upstream InstructIR backbone (git submodule, unmodified)
├── paretosteer/
│   ├── __init__.py                 # Public API exports
│   ├── __main__.py                 # Unified CLI (`python -m paretosteer ...`)
│   ├── backbone.py                 # Frozen InstructIR loader, device & text cache utilities
│   ├── data.py                     # Manifest loader, pixel-SHA256 anti-leakage & atomic I/O
│   ├── pixels.py                   # Differentiable luminance, blur, MAD & ROI utilities
│   ├── metrics.py                  # Safety v2 / v2.1 barriers, PSNR/SSIM & exact s_max cap
│   ├── lora.py                     # Zero-init LoRA, preference gate & multi-adapter composition
│   ├── losses.py                   # Physical objectives & Charbonnier RWR / Margin / SC-DPO losses
│   ├── train_lora.py               # Light-objective & offline preference LoRA trainers
│   ├── check_pyiqa_cache.py        # Offline pyiqa weight cache verification
│   ├── eval_adapters.py            # Unpaired adapter evaluation, contact sheet & blind HTML audit
│   ├── eval_paired.py              # Native-resolution paired/unpaired ID & OOD evaluation
│   ├── route_data.py               # Anti-leakage route manifest auditing & scene-clustered splits
│   ├── route_cache.py              # Atomic sharded feature/label cache for frozen experts
│   ├── router.py                   # 3-seed two-stage router training & FP64 conformal calibration
│   ├── route_eval.py               # Frozen calibrated router evaluation & bootstrap CIs
│   ├── test_paretosteer.py         # Core LoRA, safety, training & paired-eval unit tests
│   └── test_router.py              # Routing, anti-leakage, caching & calibration unit tests
├── requirements.txt                # Core dependencies
├── pyproject.toml                  # Package & linter configuration
└── LICENSE                         # MIT License
```

---

## Installation

```bash
git clone --recursive https://github.com/YYnoM/ir_post_training.git
cd ir_post_training

# Install CUDA-matched torch and torchvision first, then:
pip install -r requirements.txt
# Optional: for offline FR/NR IQA metrics (LPIPS, DISTS, MUSIQ, MANIQA, TOPIQ)
pip install pyiqa
```

Place `InstructIR-7d` weights (`im_instructir-7d.pt`, `lm_instructir-7d.pt`) under `InstructIR/models/` following upstream [InstructIR](https://github.com/mv-lab/InstructIR), then build the text prompt cache:

```bash
python -m paretosteer text --encoder TaylorAI/bge-micro-v2 --cache runs/text_v2.pt
```

---

## Quickstart

### Run All Unit Tests

```bash
python -m unittest discover -s paretosteer -p "test_*.py" -v
```

### Core CLI Workflows

```bash
# 1. Train LoRA adapters (physical axes or offline preference pairs)
python -m paretosteer train-lora-light --manifest data/dev_manifest.csv --cache runs/text_v2.pt --objective clean --out runs/clean
python -m paretosteer train-lora-pref  --manifest runs/pairs.jsonl --cache runs/text_v2.pt --loss-type sc_dpo_win --out runs/sc_dpo_win

# 2. Native-resolution paired ID/OOD evaluation with strength sweep & exact PSNR budgets
python -m paretosteer eval-paired --manifest data/paired_eval.csv --cache runs/text_v2.pt \
  --adapters clean=runs/clean/adapter_final.pt --strengths 0,0.25,0.5,0.75,1.0 --out runs/eval_paired

# 3. Audited dataset -> feature cache -> 3-seed router -> conformal calibration -> frozen eval
python -m paretosteer route-audit      --manifest data/route_raw.csv --out runs/route_audit --split-ratios 0.6,0.1,0.15,0.15
python -m paretosteer route-cache      --manifest runs/route_audit/route_manifest.csv --cache runs/text_v2.pt --adapters ... --out runs/route_cache
python -m paretosteer train-router     --cache-dir runs/route_cache --out runs/router_ckpt
python -m paretosteer calibrate-router --manifest runs/route_audit/route_manifest.csv --cache runs/text_v2.pt --router-ckpt runs/router_ckpt/router.pt --adapters ... --out runs/router_cal
python -m paretosteer eval-router      --manifest runs/route_audit/route_manifest.csv --cache runs/text_v2.pt --router-ckpt runs/router_ckpt/router.pt --calibration runs/router_cal/calibration.json --adapters ... --out runs/router_eval
```
