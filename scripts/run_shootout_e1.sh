#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" PYTHONUNBUFFERED=1
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0}; TRAIN_DEVICE=${TRAIN_DEVICE:-cuda:0}
MANIFEST=${MANIFEST:-data/dev_manifest.csv}; CACHE=${CACHE:-runs/text_v2.pt}
CROP=${CROP:-256}; LIMIT=${LIMIT:-10}; MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
INCLUDE_TIE_ARM=${INCLUDE_TIE_ARM:-1}; EXCLUDE_SCENES=${EXCLUDE_SCENES:-}
REPLAY_SOURCE=${REPLAY_SOURCE:-}; REPLAY_BACKEND=${REPLAY_BACKEND:-}; REPLAY_NO_REF=${REPLAY_NO_REF:-0}
Q_INSIGHT_SUBFOLDER=${Q_INSIGHT_SUBFOLDER-comparison}
VQ_R1_MODEL=${VQ_R1_MODEL:-TianheWu/VisualQuality-R1-7B}; Q_INSIGHT_MODEL=${Q_INSIGHT_MODEL:-ByteDance/Q-Insight}
if [[ -n "$REPLAY_SOURCE" ]]; then
  if [[ ! -f "$REPLAY_SOURCE/mine/candidate_queue.jsonl" || ! -f "$REPLAY_SOURCE/score/stage2_duels.jsonl" ]]; then
    echo "[ERROR] Invalid REPLAY_SOURCE (missing mine/candidate_queue.jsonl or score/stage2_duels.jsonl): $REPLAY_SOURCE" >&2
    exit 2
  fi
else
  for d in result/run_posttrain_phase1_*/runs/*; do
    if [[ -f "$d/mine/candidate_queue.jsonl" && -f "$d/score/stage2_duels.jsonl" ]]; then
      if [[ -n "$(find "$d/mine" -name '*.png' -print -quit 2>/dev/null)" ]]; then
        REPLAY_SOURCE="$d"
      fi
    fi
  done
fi
if [[ -z "${VLM_PYTHON:-}" ]]; then
  if [[ -x .venv-vlm/bin/python ]]; then
    VLM_PYTHON=.venv-vlm/bin/python
  else
    VLM_PYTHON=/root/autodl-tmp/venvs/vlm/bin/python
  fi
fi
if [[ ! -x "$VLM_PYTHON" ]]; then
  echo "[ERROR] Isolated VLM_PYTHON not executable: $VLM_PYTHON" >&2
  exit 2
fi
PROVENANCE_VARS=(INCLUDE_TIE_ARM EXCLUDE_SCENES REPLAY_SOURCE REPLAY_BACKEND REPLAY_NO_REF)
source scripts/_common.sh
require_bool_vars AUTO_SHUTDOWN INCLUDE_TIE_ARM REPLAY_NO_REF
provenance "$VLM_PYTHON"
if [[ -z "$EXCLUDE_SCENES" ]]; then
  EXCLUDE_SCENES="$OUT/gate_a_exclude.json"
  "$VLM_PYTHON" - "$MANIFEST" "$EXCLUDE_SCENES" <<'PY'
import json
import sys
from pathlib import Path
from paretosteer.data import load_manifest, scene_cluster_id, stratified_select

items = load_manifest(Path(sys.argv[1]), split="dev")
gate_a, _ = stratified_select(items, 20, 2026)
excluded = {i.scene_id for i in gate_a}
dn_clusters = {scene_cluster_id(i.scene_id, i.task) for i in gate_a if i.task == "denoising"}
for i in items:
    if i.task == "denoising" and scene_cluster_id(i.scene_id, i.task) in dn_clusters:
        excluded.add(i.scene_id)
Path(sys.argv[2]).write_text(json.dumps(sorted(excluded)), encoding="utf8")
PY
fi
arm() {
  local name=$1 backend=$2 model=$3; shift 3
  run "$name" "$VLM_PYTHON" -m paretosteer gate-a-7b --manifest "$MANIFEST" --cache "$CACHE" \
    --out "$OUT/$name" --backend "$backend" --model-id "$model" --device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" \
    --crop "$CROP" --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS" --shootout --exclude-scenes "$EXCLUDE_SCENES" "$@"
}
arm arm_d_vqr1 visualquality_r1 "$VQ_R1_MODEL"
arm arm_a_qinsight_ref q_insight_cmp "$Q_INSIGHT_MODEL" --subfolder "$Q_INSIGHT_SUBFOLDER"
arm arm_b_qinsight_noref q_insight_cmp "$Q_INSIGHT_MODEL" --subfolder "$Q_INSIGHT_SUBFOLDER" --no-ref
if [[ "$INCLUDE_TIE_ARM" == 1 ]]; then
  arm arm_c_qinsight_tie q_insight_cmp "$Q_INSIGHT_MODEL" --subfolder "$Q_INSIGHT_SUBFOLDER" --allow-tie
fi
finalist_failed=0
if [[ -z "$REPLAY_BACKEND" ]]; then
  if sel=$("$VLM_PYTHON" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

best = None
for p in sorted(Path(sys.argv[1]).glob("arm_*/gate_a_7b_report.json")):
    r = json.loads(p.read_text(encoding="utf8"))
    if r.get("allow_tie") or r.get("backend") == "mock" or r.get("shootout_pass") is not True:
        continue
    tr = [c["standalone_rejection"] for c in r["traps"].values()]
    trap_acc = sum(tr) / max(len(tr), 1)
    if not (
        r["parse_rate"] >= 0.99
        and r["truncation_rate"] == 0.0
        and r["halo_conflict_rate"] <= 0.15
        and r["benign_rejection_rate"] <= 0.70
        and r["fixed_position_rate"] <= 0.35
        and trap_acc >= 0.65
        and r["both_decisive_swap_consistency"] >= 0.75
        and r["decisive_coverage"] >= 0.60
        and r["double_tie_rate"] <= 0.40
    ):
        continue
    k = (
        round(trap_acc, 4),
        -round(r["fixed_position_rate"], 4),
        r["both_decisive_swap_consistency"],
    )
    if best is None or k > best[0]:
        best = (k, r["backend"], 0 if r.get("use_ref", True) else 1)
if best is None:
    sys.exit(1)
print(best[1], best[2])
PY
  ); then
    read -r REPLAY_BACKEND REPLAY_NO_REF <<< "$sel"
  else
    finalist_failed=1
  fi
else
  if ! "$VLM_PYTHON" - "$OUT" "$REPLAY_BACKEND" "$REPLAY_NO_REF" <<'PY'
import json
import sys
from pathlib import Path

want_be, want_ref = sys.argv[2], sys.argv[3] != "1"
ok = False
for p in sorted(Path(sys.argv[1]).glob("arm_*/gate_a_7b_report.json")):
    r = json.loads(p.read_text(encoding="utf8"))
    if (
        r.get("backend") == want_be
        and bool(r.get("use_ref", True)) == want_ref
        and not r.get("allow_tie")
        and r.get("shootout_pass") is True
    ):
        ok = True
        break
sys.exit(0 if ok else 1)
PY
  then
    finalist_failed=1
  fi
fi
if [[ "$finalist_failed" == 0 && -n "$REPLAY_SOURCE" && -f "$REPLAY_SOURCE/score/stage2_duels.jsonl" ]]; then
  rx=()
  case "$REPLAY_BACKEND" in
    visualquality_r1) rmodel=$VQ_R1_MODEL ;;
    q_insight_cmp) rmodel=$Q_INSIGHT_MODEL; rx=(--subfolder "$Q_INSIGHT_SUBFOLDER") ;;
    *) rmodel=$REPLAY_BACKEND ;;
  esac
  if [[ "$REPLAY_NO_REF" == 1 ]]; then
    rx+=(--no-ref)
  fi
  run replay_ww "$VLM_PYTHON" -m paretosteer replay-ww-7b --source-dir "$REPLAY_SOURCE" --out "$OUT/replay_ww" \
    --backend "$REPLAY_BACKEND" --model-id "$rmodel" "${rx[@]}" --device "$TRAIN_DEVICE" --judge-device "$JUDGE_DEVICE" --max-new-tokens "$MAX_NEW_TOKENS"
fi
run summary "$VLM_PYTHON" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(f"{'arm':22s} {'parse':>6s} {'trunc':>6s} {'trap':>6s} {'halo':>6s} {'bd_sc':>6s} {'fpos':>6s} {'tie':>6s} {'p50ms':>7s} shootout")
for p in sorted(out.glob("arm_*/gate_a_7b_report.json")):
    r = json.loads(p.read_text(encoding="utf8"))
    tr = [c["standalone_rejection"] for c in r["traps"].values()]
    status = "SHOOTOUT_PASS" if r.get("shootout_pass") else "SHOOTOUT_FAIL"
    print(f"{p.parent.name:22s} {r['parse_rate']:6.3f} {r['truncation_rate']:6.3f} {sum(tr)/len(tr):6.3f} {r['halo_conflict_rate']:6.3f} {r['both_decisive_swap_consistency']:6.3f} {r['fixed_position_rate']:6.3f} {r['double_tie_rate']:6.3f} {r['p50_ms']:7.0f} {status}")
if (rp := out / "replay_ww/ww_replay_report.json").is_file():
    r = json.loads(rp.read_text(encoding="utf8"))
    print(f"\nREPLAY ({r['backend']}, ref={r['use_ref']}): resolved={r['resolved']}/{r['attempted']} ({r['resolution_rate']:.1%}) bd_sc={r['both_decisive_swap_consistency']:.3f} fpos={r['fixed_position_rate']:.3f} go_pass={r['go_pass']}")
else:
    print("\n[WARN] WW replay skipped (no REPLAY_SOURCE discovered or finalist failed).")
PY
if [[ "$finalist_failed" == 1 ]]; then
  echo "[FAIL] No shootout arm passed minimum calibration checks" >&2
  exit 1
fi
if [[ -f "$OUT/replay_ww/ww_replay_report.json" ]]; then
  "$VLM_PYTHON" - "$OUT/replay_ww/ww_replay_report.json" <<'PY' || exit 1
import json
import sys

r = json.loads(open(sys.argv[1], encoding="utf8").read())
if r.get("go_pass") is not True:
    sys.exit(f"[FAIL] WW replay failed go_pass: resolved={r.get('resolved')}/{r.get('attempted')}, repeat={r.get('repeat_consistency')}")
PY
fi
