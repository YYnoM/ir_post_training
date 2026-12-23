#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" PYTHONUNBUFFERED=1
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0}
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda:0}
JUDGE_DEVICE=${JUDGE_DEVICE:-cuda:1}
MANIFEST=${MANIFEST:-data/dev_manifest.csv}
CACHE=${CACHE:-runs/text_v2.pt}
CROP=${CROP:-256}
LIMIT=${LIMIT:-20}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
BACKENDS=${BACKENDS:-q_insight_cmp}
Q_INSIGHT_SUBFOLDER=${Q_INSIGHT_SUBFOLDER-comparison}
VQ_R1_MODEL=${VQ_R1_MODEL:-TianheWu/VisualQuality-R1-7B}
Q_INSIGHT_MODEL=${Q_INSIGHT_MODEL:-ByteDance/Q-Insight}
QWEN7B_MODEL=${QWEN7B_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
if [[ -z "${VLM_PYTHON:-}" ]]; then
  if [[ -x ".venv-vlm/bin/python" ]]; then
    VLM_PYTHON=".venv-vlm/bin/python"
  elif [[ -x "/root/autodl-tmp/venvs/vlm/bin/python" ]]; then
    VLM_PYTHON="/root/autodl-tmp/venvs/vlm/bin/python"
  else
    VLM_PYTHON=python
  fi
fi
PROVENANCE_VARS=(BACKENDS QWEN7B_MODEL)
source scripts/_common.sh
provenance "$VLM_PYTHON"
IFS=, read -ra judges <<< "$BACKENDS"
failed=0
for backend in "${judges[@]}"; do
  extra=()
  case "$backend" in
    visualquality_r1) model=$VQ_R1_MODEL ;;
    q_insight_cmp) model=$Q_INSIGHT_MODEL; extra=(--subfolder "$Q_INSIGHT_SUBFOLDER") ;;
    qwen25_vl_7b) model=$QWEN7B_MODEL ;;
    mock) model=mock ;;
    *) echo "Unknown backend $backend" >&2; exit 2 ;;
  esac
  run "$backend" "$VLM_PYTHON" -m paretosteer gate-a-7b --manifest "$MANIFEST" --cache "$CACHE" \
    --out "$OUT/$backend" --backend "$backend" --model-id "$model" "${extra[@]}" \
    --device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" --crop "$CROP" \
    --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS"
  "$VLM_PYTHON" - "$OUT/$backend/gate_a_7b_report.json" <<'PY' || failed=1
import json
import sys

with open(sys.argv[1], encoding="utf8") as report:
    if json.load(report).get("automated_verdict") != "GATE_A_7B_PASS":
        sys.exit(f"Gate A-7B failed: {sys.argv[1]}")
PY
done
exit "$failed"
