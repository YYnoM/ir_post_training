# Safety-Constrained LoRA Post-Training for All-in-One Image Restoration

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation skeleton for **GT-free, safety-constrained LoRA post-training** on top of a frozen all-in-one image restoration backbone ([InstructIR-7d](https://github.com/mv-lab/InstructIR)).

---

## Overview

All-in-one image restoration models often leave perceptual quality and user preference alignment on the table when evaluated on unseen real-world degradations, while naive reward-driven post-training frequently hacks no-reference IQA/VLM judges via over-sharpening halos, luminance clipping, or upsampling checkerboard artifacts.

This repository provides a modular, reproducible post-training framework built around four core components:

1. **Zero-Initialized LoRA Adaptation (`LoRAInstructIR`)** — Injects rank-decomposed LoRA adapters into the `1x1` projections of `middle_blks`, `decoders`, and `dec_cond` inside a frozen `InstructIR-7d` backbone (~1.73% trainable parameters at `rank=8`), with exact identity at initialization, zero-overhead weight merging for Phase 1 inference, and built-in rank-wise preference gating (`PreferenceLoRAGate`) for Phase 2 continuous Pareto steering.
2. **Safety v2.1 Artifact Barrier (`safety_penalty_v21`)** — Differentiable reference-anchored guardrails against structural drift (`C_struct`), local blotch/border/waxy artifacts (`C_loc`), edge ringing/halo overshoot (`C_halo`), highlight/shadow clipping, and detrended `2x2`/`4x4` periodic checkerboard artifacts (`C_checker`).
3. **Two-Stage 7B Expert VLM Judge & Gate A-7B (`judge_7b.py`)** — Decoupled evaluation and preference labeling via `VisualQuality-R1-7B` (fast single-image pre-screening) and `Q-Insight` comparison head (bidirectional `AB`/`BA` swap-consistent pairwise adjudication), plus a leak-free `gate-a-7b` calibration suite over 9 synthetic traps and 5 benign edits.
4. **Offline Pure-Neural Preference Optimization (`mine_pairs.py`, `losses.py`, `train_lora.py`)** — Mines strictly neural candidates (baseline `y0`, lightweight `LIQE` LoRA explorers, prompt neighbors, and inverse-aligned geometric TTA — zero synthetic sharpening teachers), filters winners through Safety v2.1, and trains with `RWR`, `Margin Ranking`, `SC-DPO`, or `SC-DPO + WinnerReg` (using smooth Charbonnier distance and per-task automatic `beta` calibration), alongside a single-GPU differentiable `LIQE_full` baseline.

```text
Frozen InstructIR-7d + Zero-Init LoRA (GPU 0)
   ├── Stage 0: Lightweight Differentiable LIQE Explorers  --> train-lora-light
   ├── Stage 1: Pure-Neural Candidate Mining + Safety v2.1 --> mine-candidates
   ├── Stage 2: 7B Expert VLM Scoring (GPU 1, Isolated Env)--> score-queue-7b
   └── Stage 3: Safety-Constrained Preference Optimization --> train-lora-pref (RWR / SC-DPO+WinnerReg)
```

---

## Repository Structure

```text
ir_post_training/
├── InstructIR/                     # Upstream InstructIR backbone (git submodule, unmodified)
├── paretosteer/
│   ├── __init__.py                 # Public API exports
│   ├── __main__.py                 # Unified CLI (`python -m paretosteer ...`)
│   ├── lora.py                     # Zero-init LoRA & preference-conditioned gating
│   ├── losses.py                   # Charbonnier RWR, Margin, SC-DPO (+WinnerReg), LIQE hinge
│   ├── train_lora.py               # Lightweight differentiable & offline preference trainers
│   ├── metrics.py                  # Safety v2 / v2.1 barriers & restoration metrics
│   ├── judge_7b.py                 # 7B expert VLM judges, Gate A-7B & offline queue scorer
│   ├── mine_pairs.py               # Pure-neural candidate mining & Safety v2.1 filtering
│   ├── backbone.py                 # Frozen InstructIR loader, text SVD basis & steering utils
│   ├── data.py                     # Leak-free input-only manifest loader & split guards
│   ├── pixels.py                   # Differentiable color/luminance & image operators
│   ├── judge.py                    # Input-fixed ROI bank & pairwise judge utilities
│   ├── gates.py                    # Calibration gates & benign edit suite
│   ├── diagnostic_b0.py            # Pre-training action-space & IQA diagnostic suite
│   ├── check_pyiqa_cache.py        # Offline pyiqa weight cache verification
│   └── test_paretosteer.py         # Unit & CPU end-to-end integration test suite (32 tests)
├── scripts/
│   ├── run_gate_a_7b.sh            # Dual-GPU Gate A-7B judge calibration runner
│   └── run_posttrain_phase1.sh     # Dual-GPU Phase 1 LoRA post-training pipeline
├── requirements.txt                # Core training & evaluation dependencies
├── requirements_vlm.txt            # Isolated 7B VLM judge dependencies (transformers <5)
├── pyproject.toml                  # Package & linter configuration
└── LICENSE                         # MIT License
```

---

## Installation

### 1. Clone with the InstructIR Submodule

```bash
git clone --recursive https://github.com/YYnoM/ir_post_training.git
cd ir_post_training
```

### 2. Core Training Environment

Install CUDA-matched `torch` and `torchvision` first, then install core requirements:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# Optional: for lightweight differentiable LIQE training / IQA diagnostics
pip install pyiqa
```

### 3. Isolated 7B VLM Judge Environment (Recommended for Dual-GPU Runs)

Because `pyiqa` may upgrade `transformers` past `<5`, keep the 7B VLM judge in a separate virtual environment:

```bash
python -m venv .venv-vlm
.venv-vlm/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv-vlm/bin/pip install -r requirements_vlm.txt
```

### 4. Pretrained Weights & Data Preparation

1. Place `InstructIR-7d` weights (`im_instructir-7d.pt`, `lm_instructir-7d.pt`) under `InstructIR/models/` following the upstream [InstructIR](https://github.com/mv-lab/InstructIR) instructions.
2. Build an input-only degradation manifest (with automatic benchmark-name leakage protection) and precompute the prompt embedding cache:

```bash
python -m paretosteer prepare /path/to/degraded_images data/dev_manifest.csv --per-task 32
python -m paretosteer text --encoder TaylorAI/bge-micro-v2 --cache runs/text_v2.pt
```

3. For 7B VLM preference labeling, download the required Hugging Face checkpoints locally:
   - `TianheWu/VisualQuality-R1-7B`
   - `ByteDance/Q-Insight` (`comparison/*` subfolder only)

---

## Quickstart

### Run the Unit & End-to-End Test Suite (CPU-Friendly)

```bash
python -m unittest paretosteer.test_paretosteer -v
```

### Step 1: Gate A-7B Judge Calibration

```bash
BACKENDS=visualquality_r1,q_insight_cmp \
VQ_R1_MODEL=/path/to/VisualQuality-R1-7B \
Q_INSIGHT_MODEL=/path/to/Q-Insight \
bash scripts/run_gate_a_7b.sh
```

### Step 2: Phase 1 LoRA Post-Training Pipeline

```bash
# Quick dual-GPU smoke test
LIGHT_STEPS=10 PREF_STEPS=10 LIMIT=4 REQUIRE_YIELD_GATE=0 \
VQ_R1_MODEL=/path/to/VisualQuality-R1-7B \
Q_INSIGHT_MODEL=/path/to/Q-Insight \
bash scripts/run_posttrain_phase1.sh

# Full Phase 1 run (RWR vs. SC-DPO + WinnerReg on identical mined pairs)
VQ_R1_MODEL=/path/to/VisualQuality-R1-7B \
Q_INSIGHT_MODEL=/path/to/Q-Insight \
bash scripts/run_posttrain_phase1.sh
```

### Individual CLI Subcommands

```bash
python -m paretosteer train-lora-light --manifest data/dev_manifest.csv --cache runs/text_v2.pt --out runs/light
python -m paretosteer mine-candidates  --manifest data/dev_manifest.csv --cache runs/text_v2.pt --out runs/mine --adapters runs/light/adapter_final.pt
python -m paretosteer score-queue-7b   --queue runs/mine/candidate_queue.jsonl --out runs/score
python -m paretosteer train-lora-pref  --manifest runs/score/pairs.jsonl --cache runs/text_v2.pt --loss-type sc_dpo_win --out runs/sc_dpo_win
```

---

## Citation

If you find this codebase useful for your research, please consider citing:

```bibtex
@misc{ir_post_training_2026,
  title  = {Safety-Constrained LoRA Post-Training for All-in-One Image Restoration},
  author = {YYnoM},
  year   = {2026},
  url    = {https://github.com/YYnoM/ir_post_training}
}
```

## Acknowledgements

This codebase builds upon [InstructIR](https://github.com/mv-lab/InstructIR), [VisualQuality-R1](https://huggingface.co/TianheWu/VisualQuality-R1-7B), [Q-Insight](https://huggingface.co/ByteDance/Q-Insight), and [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).
