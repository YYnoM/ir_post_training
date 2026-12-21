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
LIMIT=${LIMIT:-0}
LIGHT_STEPS=${LIGHT_STEPS:-300}
PREF_STEPS=${PREF_STEPS:-300}
BATCH_SIZE=${BATCH_SIZE:-4}
USE_CHECKPOINT=${USE_CHECKPOINT:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
REQUIRE_YIELD_GATE=${REQUIRE_YIELD_GATE:-1}
Q_INSIGHT_SUBFOLDER=${Q_INSIGHT_SUBFOLDER-comparison}
VQ_R1_MODEL=${VQ_R1_MODEL:-TianheWu/VisualQuality-R1-7B}
Q_INSIGHT_MODEL=${Q_INSIGHT_MODEL:-ByteDance/Q-Insight}
if [[ -z "${VLM_PYTHON:-}" ]]; then
  if [[ -x ".venv-vlm/bin/python" ]]; then
    VLM_PYTHON=".venv-vlm/bin/python"
  else
    VLM_PYTHON="/root/autodl-tmp/venvs/vlm/bin/python"
  fi
fi
BASE_PYTHON=${BASE_PYTHON:-python}
if [[ ! -x "$VLM_PYTHON" ]]; then
  echo "[ERROR] Isolated VLM_PYTHON not executable: $VLM_PYTHON (create venv with requirements_vlm.txt or set VLM_PYTHON)" >&2
  exit 2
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
    declare -p TRAIN_DEVICE JUDGE_DEVICE CROP LIMIT LIGHT_STEPS PREF_STEPS BATCH_SIZE USE_CHECKPOINT MAX_NEW_TOKENS REQUIRE_YIELD_GATE MANIFEST CACHE VQ_R1_MODEL Q_INSIGHT_MODEL Q_INSIGHT_SUBFOLDER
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
provenance "$BASE_PYTHON" "$VLM_PYTHON"
run tests "$BASE_PYTHON" -m unittest paretosteer.test_paretosteer -v
run cache "$BASE_PYTHON" -m paretosteer check-pyiqa-cache --models liqe --offline --device "$TRAIN_DEVICE"
base=("$BASE_PYTHON" -m paretosteer)
opts=(--cache "$CACHE" --device "$TRAIN_DEVICE" --crop "$CROP")
train_opts=(--batch-size "$BATCH_SIZE")
if [[ "$USE_CHECKPOINT" == 1 ]]; then
  train_opts+=(--use-checkpoint)
fi
light() {
  run "$1" "${base[@]}" train-lora-light "${opts[@]}" "${train_opts[@]}" \
    --steps "$LIGHT_STEPS" --manifest "$MANIFEST" --out "$OUT/$1" \
    --lift-weight "$2" --safe-weight "$3" --seed "$4"
}
light exp_light_base .25 2 2026
light exp_light_sharp .55 1 2027
light exp_light_safe .12 4 2028
run mine "${base[@]}" mine-candidates "${opts[@]}" --manifest "$MANIFEST" --out "$OUT/mine" --limit "$LIMIT" \
  --adapters "$OUT/exp_light_base/adapter_final.pt,$OUT/exp_light_sharp/adapter_final.pt,$OUT/exp_light_safe/adapter_final.pt"
run score "$VLM_PYTHON" -m paretosteer score-queue-7b --queue "$OUT/mine/candidate_queue.jsonl" \
  --out "$OUT/score" --judge-device "$JUDGE_DEVICE" --stage1-model "$VQ_R1_MODEL" \
  --stage2-model "$Q_INSIGHT_MODEL" --stage2-subfolder "$Q_INSIGHT_SUBFOLDER" \
  --max-new-tokens "$MAX_NEW_TOKENS"
pairs="$OUT/score/pairs.jsonl"
[[ -s "$pairs" ]] || { echo "[ERROR] No training pairs produced in $pairs" >&2; exit 1; }
if [[ "$REQUIRE_YIELD_GATE" == 1 ]]; then
  run yield_check "$BASE_PYTHON" -c '
import json, sys
rep = json.loads(open(sys.argv[1], encoding="utf8").read())
print("yield_gate_pass=", rep.get("yield_gate_pass"), "overall=", rep.get("safe_winner_yield_overall"), "per_task=", rep.get("safe_winner_yield_per_task"))
if rep.get("yield_gate_pass") is not True or rep.get("scenes_with_safe_y0_winner", 0) <= 0:
    sys.exit("Yield gate failed: insufficient safe winners beating y0 (set REQUIRE_YIELD_GATE=0 only for smoke tests)")
' "$OUT/score/score_report.json"
fi
for loss in rwr sc_dpo_win; do
  run "$loss" "${base[@]}" train-lora-pref "${opts[@]}" "${train_opts[@]}" \
    --steps "$PREF_STEPS" --manifest "$pairs" --loss-type "$loss" --out "$OUT/$loss"
done
