#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" PYTHONUNBUFFERED=1
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda:0}
BASE_PYTHON=${BASE_PYTHON:-python}
if [[ -z "${VLM_PYTHON:-}" ]]; then
  if [[ -x ".venv-vlm/bin/python" ]]; then
    VLM_PYTHON=".venv-vlm/bin/python"
  else
    VLM_PYTHON="/root/autodl-tmp/venvs/vlm/bin/python"
  fi
fi
default_judge_device() {
  local py="${BASE_PYTHON:-${VLM_PYTHON:-python}}"
  "$py" -c 'import torch; print("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")' 2>/dev/null || echo cuda:0
}
JUDGE_DEVICE=${JUDGE_DEVICE:-$(default_judge_device)}
MANIFEST=${MANIFEST:-data/dev_manifest.csv}
CACHE=${CACHE:-runs/text_v2.pt}
CROP=${CROP:-256}
PREFLIGHT_STAGE=${PREFLIGHT_STAGE:-all}
IQA_MODELS=${IQA_MODELS:-liqe,maniqa-pipal,musiq,topiq_nr}
SMOKE_PER_TASK=${SMOKE_PER_TASK:-2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
Q_INSIGHT_SUBFOLDER=${Q_INSIGHT_SUBFOLDER-comparison}
VQ_R1_MODEL=${VQ_R1_MODEL:-TianheWu/VisualQuality-R1-7B}
Q_INSIGHT_MODEL=${Q_INSIGHT_MODEL:-ByteDance/Q-Insight}
QWEN7B_MODEL=${QWEN7B_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
STAGE1_BACKEND=${STAGE1_BACKEND:-visualquality_r1}
STAGE2_BACKEND=${STAGE2_BACKEND:-q_insight_cmp}
STAGE2_MODEL=${STAGE2_MODEL:-}
STAGE2_USE_REF=${STAGE2_USE_REF:-1}
STAGE2_ALLOW_TIE=${STAGE2_ALLOW_TIE:-0}
STAGE2_ROI_ZOOM=${STAGE2_ROI_ZOOM:-0}
OUT_DIR=${1:-runs/preflight_gpu_$(date -u +%Y%m%dT%H%M%SZ)}
case "$PREFLIGHT_STAGE" in
  all|liqe|vlm) ;;
  *) echo "[ERROR] Unknown PREFLIGHT_STAGE: $PREFLIGHT_STAGE (expected all|liqe|vlm)" >&2; exit 2 ;;
esac
for bvar in STAGE2_USE_REF STAGE2_ALLOW_TIE STAGE2_ROI_ZOOM; do
  if [[ "${!bvar}" != 0 && "${!bvar}" != 1 ]]; then
    echo "[ERROR] Invalid boolean $bvar=${!bvar} (expected 0 or 1)" >&2
    exit 2
  fi
done
if [[ "$STAGE2_BACKEND" == q_insight_cmp ]]; then
  eff_s2_model="${STAGE2_MODEL:-$Q_INSIGHT_MODEL}"
  eff_s2_sub="${STAGE2_SUBFOLDER-$Q_INSIGHT_SUBFOLDER}"
elif [[ "$STAGE2_BACKEND" == visualquality_r1 ]]; then
  eff_s2_model="${STAGE2_MODEL:-$VQ_R1_MODEL}"
  eff_s2_sub="${STAGE2_SUBFOLDER-}"
elif [[ "$STAGE2_BACKEND" == qwen25_vl_7b ]]; then
  eff_s2_model="${STAGE2_MODEL:-$QWEN7B_MODEL}"
  eff_s2_sub="${STAGE2_SUBFOLDER-}"
else
  eff_s2_model="${STAGE2_MODEL:-}"
  eff_s2_sub="${STAGE2_SUBFOLDER-}"
fi
if [[ "$STAGE1_BACKEND" == mock || "$STAGE2_BACKEND" == mock ]]; then
  echo "[ERROR] GPU preflight forbids mock judge backend (STAGE1_BACKEND=$STAGE1_BACKEND, STAGE2_BACKEND=$STAGE2_BACKEND)" >&2
  exit 2
fi
if [[ "$STAGE1_BACKEND" != none && "$STAGE1_BACKEND" == "$STAGE2_BACKEND" ]]; then
  echo "[ERROR] Incompatible scorer configuration: STAGE1_BACKEND == STAGE2_BACKEND == $STAGE1_BACKEND (use STAGE1_BACKEND=none)" >&2
  exit 2
fi
if [[ "$PREFLIGHT_STAGE" != liqe && ! -x "$VLM_PYTHON" ]]; then
  echo "[ERROR] Isolated VLM_PYTHON not executable: $VLM_PYTHON" >&2
  exit 2
fi
echo "=== [Pre-Flight 1/3] Local Fail-Closed Audit (zero GPU) ==="
"$BASE_PYTHON" verifications/run_all.py
if [[ "$PREFLIGHT_STAGE" == all || "$PREFLIGHT_STAGE" == liqe ]]; then
  echo "=== [Pre-Flight 2/3] Real-GPU IQA Cache + LIQE/LoRA Grad Scan (BASE_PYTHON) ==="
  "$BASE_PYTHON" verifications/preflight_gpu.py --stage liqe \
    --manifest "$MANIFEST" --cache "$CACHE" --out "$OUT_DIR" \
    --train-device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" --crop "$CROP" \
    --iqa-models "$IQA_MODELS" \
    --stage1-backend "$STAGE1_BACKEND" --stage2-backend "$STAGE2_BACKEND"
fi
if [[ "$PREFLIGHT_STAGE" == all || "$PREFLIGHT_STAGE" == vlm ]]; then
  echo "=== [Pre-Flight 3/3] Real-GPU 7B VLM Smoke Gate ($STAGE1_BACKEND + $STAGE2_BACKEND, VLM_PYTHON) ==="
  vlm_opts=(
    --stage1-backend "$STAGE1_BACKEND" --stage1-model "$VQ_R1_MODEL"
    --stage2-backend "$STAGE2_BACKEND" --stage2-model "$eff_s2_model"
    --stage2-subfolder "$eff_s2_sub" --max-new-tokens "$MAX_NEW_TOKENS"
  )
  if [[ "$STAGE2_USE_REF" == 0 ]]; then
    vlm_opts+=(--no-stage2-ref)
  fi
  if [[ "$STAGE2_ALLOW_TIE" == 1 ]]; then
    vlm_opts+=(--stage2-allow-tie)
  fi
  if [[ "$STAGE2_ROI_ZOOM" == 1 ]]; then
    vlm_opts+=(--stage2-roi-zoom)
  fi
  "$VLM_PYTHON" verifications/preflight_gpu.py --stage vlm \
    --manifest "$MANIFEST" --cache "$CACHE" --out "$OUT_DIR" \
    --train-device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" \
    --crop "$CROP" --per-task "$SMOKE_PER_TASK" "${vlm_opts[@]}"
fi
