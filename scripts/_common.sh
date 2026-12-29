#!/usr/bin/env bash
set -euo pipefail
SCRIPT_NAME=$(basename "$0")
SCRIPT_REL="scripts/$SCRIPT_NAME"
RUN="${SCRIPT_NAME%.sh}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUT="runs/$RUN"
LOGS="logs/$RUN"
mkdir -p "$OUT" "$LOGS"
default_judge_device() {
  local py="${BASE_PYTHON:-${VLM_PYTHON:-python}}"
  "$py" -c 'import torch; print("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")' 2>/dev/null || echo cuda:0
}
require_bool_vars() {
  local v
  for v in "$@"; do
    if [[ "${!v}" != "0" && "${!v}" != "1" ]]; then
      echo "[ERROR] $v must be 0 or 1 (got '${!v}')" >&2
      exit 2
    fi
  done
}
JUDGE_DEVICE=${JUDGE_DEVICE:-$(default_judge_device)}
PKG_PATH="$PWD/$RUN.tar.gz"
PKG_TMP="$PKG_PATH.tmp"
finish() {
  local run_status=$?
  trap - EXIT INT TERM
  set +e
  local status=$run_status
  local archive_ok=0
  local extra=()
  if [[ "$SCRIPT_REL" != scripts/run_shootout_e1.sh && -f scripts/run_shootout_e1.sh ]]; then
    extra+=(scripts/run_shootout_e1.sh)
  fi
  if [[ -d verifications/artifacts ]]; then
    extra+=(verifications/artifacts)
  fi
  echo "$run_status" > "$LOGS/run_exit_code"
  rm -f "$PKG_TMP"
  if tar --exclude='*/tensors/*.pt' --exclude='*.safetensors' --exclude='*.pth' --exclude='*.bin' \
      -czf "$PKG_TMP" "$OUT" "$LOGS" "$SCRIPT_REL" scripts/_common.sh scripts/preflight_gpu.sh \
      requirements_vlm.txt paretosteer/*.py verifications/*.py ${extra[@]+"${extra[@]}"} &&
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
    declare -p TRAIN_DEVICE JUDGE_DEVICE CROP LIMIT MAX_NEW_TOKENS MANIFEST CACHE VQ_R1_MODEL Q_INSIGHT_MODEL Q_INSIGHT_SUBFOLDER "${PROVENANCE_VARS[@]}"
    for py in "$@"; do
      "$py" --version
      "$py" -m pip list
    done
    sha256sum paretosteer/*.py verifications/*.py "$SCRIPT_REL" scripts/_common.sh scripts/preflight_gpu.sh \
      requirements_vlm.txt "$MANIFEST" "$CACHE"
  } > "$LOGS/provenance.txt" 2>&1
}
run() {
  local log="$LOGS/$1.log"
  shift
  printf '%q ' "$@" >> "$LOGS/provenance.txt"
  echo >> "$LOGS/provenance.txt"
  "$@" 2>&1 | tee "$log"
}
