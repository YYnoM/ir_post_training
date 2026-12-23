#!/usr/bin/env bash
set -euo pipefail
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
      -czf "$PKG_TMP" "$OUT" "$LOGS" "$SCRIPT_REL" scripts/_common.sh requirements_vlm.txt paretosteer/*.py &&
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
    sha256sum paretosteer/*.py "$SCRIPT_REL" scripts/_common.sh requirements_vlm.txt "$MANIFEST" "$CACHE"
  } > "$LOGS/provenance.txt" 2>&1
}
run() {
  local log="$LOGS/$1.log"
  shift
  printf '%q ' "$@" >> "$LOGS/provenance.txt"
  echo >> "$LOGS/provenance.txt"
  "$@" 2>&1 | tee "$log"
}
