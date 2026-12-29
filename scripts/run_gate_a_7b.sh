#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" PYTHONUNBUFFERED=1
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0}
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda:0}
MANIFEST=${MANIFEST:-data/dev_manifest.csv}
CACHE=${CACHE:-runs/text_v2.pt}
CROP=${CROP:-256}
LIMIT=${LIMIT:-20}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
BACKENDS=${BACKENDS:-q_insight_cmp}
USE_REF=${USE_REF:-1}
ALLOW_TIE=${ALLOW_TIE:-0}
ROI_ZOOM=${ROI_ZOOM:-0}
USE_V2_VERDICT=${USE_V2_VERDICT:-1}
GATE_A_ARGS=${GATE_A_ARGS:-}
Q_INSIGHT_SUBFOLDER=${Q_INSIGHT_SUBFOLDER-comparison}
VQ_R1_MODEL=${VQ_R1_MODEL:-TianheWu/VisualQuality-R1-7B}
Q_INSIGHT_MODEL=${Q_INSIGHT_MODEL:-ByteDance/Q-Insight}
QWEN7B_MODEL=${QWEN7B_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
if [[ -z "${VLM_PYTHON:-}" ]]; then
  if [[ -x ".venv-vlm/bin/python" ]]; then
    VLM_PYTHON=".venv-vlm/bin/python"
  else
    VLM_PYTHON="/root/autodl-tmp/venvs/vlm/bin/python"
  fi
fi
if [[ ! -x "$VLM_PYTHON" ]]; then
  echo "[ERROR] Isolated VLM_PYTHON not executable: $VLM_PYTHON (create venv with requirements_vlm.txt or set VLM_PYTHON)" >&2
  exit 2
fi
user_args=()
if [[ -n "$GATE_A_ARGS" ]]; then
  read -ra user_args <<< "$GATE_A_ARGS"
  for arg in "${user_args[@]}"; do
    if [[ "$arg" == "--shootout" || "$arg" == --shootout=* ]]; then
      echo "[ERROR] --shootout is forbidden in run_gate_a_7b.sh; use scripts/run_shootout_e1.sh" >&2
      exit 2
    fi
  done
fi
PROVENANCE_VARS=(BACKENDS QWEN7B_MODEL USE_REF ALLOW_TIE ROI_ZOOM USE_V2_VERDICT GATE_A_ARGS)
source scripts/_common.sh
require_bool_vars AUTO_SHUTDOWN USE_REF ALLOW_TIE ROI_ZOOM USE_V2_VERDICT
provenance "$VLM_PYTHON"
IFS=, read -ra judges <<< "$BACKENDS"
if [[ "$USE_V2_VERDICT" == 1 ]]; then
  if (( LIMIT < 20 )); then
    echo "[ERROR] Formal Gate A v2 certification requires LIMIT >= 20 (got $LIMIT)" >&2
    exit 2
  fi
  for backend in "${judges[@]}"; do
    if [[ "$backend" == "mock" ]]; then
      echo "[ERROR] Formal Gate A v2 certification forbids backend=mock" >&2
      exit 2
    fi
  done
fi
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
  if [[ "$USE_REF" == 0 ]]; then
    extra+=(--no-ref)
  fi
  if [[ "$ALLOW_TIE" == 1 ]]; then
    extra+=(--allow-tie)
  fi
  if [[ "$ROI_ZOOM" == 1 ]]; then
    extra+=(--roi-zoom)
  fi
  if (( ${#user_args[@]} > 0 )); then
    extra+=("${user_args[@]}")
  fi
  run "$backend" "$VLM_PYTHON" -m paretosteer gate-a-7b --manifest "$MANIFEST" --cache "$CACHE" \
    --out "$OUT/$backend" --backend "$backend" --model-id "$model" "${extra[@]}" \
    --device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" --crop "$CROP" \
    --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS"
  "$VLM_PYTHON" - "$OUT/$backend/gate_a_7b_report.json" "$USE_V2_VERDICT" <<'PY' || failed=1
import json
import sys

rep = json.load(open(sys.argv[1], encoding="utf8"))
key, want = ("v2_verdict", "GATE_A_7B_V2_PASS") if sys.argv[2] == "1" else ("automated_verdict", "GATE_A_7B_PASS")
if rep.get(key) != want:
    sys.exit(f"Gate A-7B failed ({key}={rep.get(key)} != {want}): {sys.argv[1]}")
PY
done
exit "$failed"
