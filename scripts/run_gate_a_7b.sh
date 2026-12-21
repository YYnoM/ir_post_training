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
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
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
SCRIPT_NAME=$(basename "$0")
SCRIPT_REL="scripts/$SCRIPT_NAME"
RUN="${SCRIPT_NAME%.sh}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUT="runs/$RUN"
LOGS="logs/$RUN"
mkdir -p "$OUT" "$LOGS"
PKG_PATH="$PWD/$RUN.tar.gz"
PKG_TMP="$PKG_PATH.tmp"
finish() {
  local run_status=$?
  local status=$run_status
  local archive_ok=0
  trap - EXIT INT TERM
  set +e
  echo "$run_status" > "$LOGS/run_exit_code"
  rm -f "$PKG_TMP"
  if tar --exclude='*/tensors/*.pt' --exclude='*.safetensors' --exclude='*.pth' --exclude='*.bin' \
      -czf "$PKG_TMP" "$OUT" "$LOGS" "$SCRIPT_REL" requirements_vlm.txt paretosteer/*.py &&
      tar -tzf "$PKG_TMP" >/dev/null 2>&1 && mv -f "$PKG_TMP" "$PKG_PATH"; then
    archive_ok=1
    ls -lh "$PKG_PATH"
    echo "[OK] Verified archive: $PKG_PATH"
    if [[ -d /root/autodl-fs && -w /root/autodl-fs ]]; then
      local dest="/root/autodl-fs/$RUN.tar.gz"
      rm -f "$dest.tmp"
      if cp -f "$PKG_PATH" "$dest.tmp" && tar -tzf "$dest.tmp" >/dev/null 2>&1 && mv -f "$dest.tmp" "$dest"; then
        echo "[OK] Synced backup: $dest"
      else
        rm -f "$dest.tmp"
        echo "[WARN] Backup to /root/autodl-fs failed. Local archive preserved at $PKG_PATH" >&2
        archive_ok=0
        status=1
      fi
    fi
  else
    rm -f "$PKG_TMP"
    echo "[ERROR] Archive failed. Preserving $OUT and $LOGS" >&2
    status=1
  fi
  echo "$status" > "$LOGS/exit_code"
  sync
  if [[ "$AUTO_SHUTDOWN" == 1 && "$archive_ok" == 1 ]]; then
    echo "[INFO] Verified $PKG_PATH. Shutdown in 30 seconds. Press Ctrl+C to cancel."
    sleep 30
    if [[ -x /usr/bin/shutdown ]]; then
      /usr/bin/shutdown -h now
    else
      shutdown -h now
    fi
  fi
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
provenance() {
  {
    date -u
    git rev-parse HEAD || true
    git status --short || true
    git -C InstructIR status -sb || true
    nvidia-smi || true
    declare -p TRAIN_DEVICE JUDGE_DEVICE CROP LIMIT MAX_NEW_TOKENS MANIFEST CACHE BACKENDS VQ_R1_MODEL Q_INSIGHT_MODEL Q_INSIGHT_SUBFOLDER QWEN7B_MODEL
    for py in "$@"; do
      "$py" --version
      "$py" -m pip list
    done
    sha256sum paretosteer/*.py "$SCRIPT_REL" requirements_vlm.txt "$MANIFEST" "$CACHE"
  } > "$LOGS/provenance.txt" 2>&1
}
run() {
  local log="$LOGS/$1.log"
  shift
  printf '%q ' "$@" >> "$LOGS/provenance.txt"
  echo >> "$LOGS/provenance.txt"
  "$@" 2>&1 | tee "$log"
}
provenance "$VLM_PYTHON"
IFS=, read -ra judges <<< "$BACKENDS"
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
done
