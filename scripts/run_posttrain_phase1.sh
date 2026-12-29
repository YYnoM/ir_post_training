#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" PYTHONUNBUFFERED=1
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0}
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda:0}
MANIFEST=${MANIFEST:-data/dev_manifest.csv}
CACHE=${CACHE:-runs/text_v2.pt}
CROP=${CROP:-256}
LIMIT=${LIMIT:-0}
LIGHT_STEPS=${LIGHT_STEPS:-300}
PREF_STEPS=${PREF_STEPS:-200}
PREF_SAVE_EVERY=${PREF_SAVE_EVERY:-50}
BATCH_SIZE=${BATCH_SIZE:-4}
USE_CHECKPOINT=${USE_CHECKPOINT:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
REQUIRE_YIELD_GATE=${REQUIRE_YIELD_GATE:-1}
REQUIRE_GATE_A=${REQUIRE_GATE_A:-1}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
PREFLIGHT_STAGE=${PREFLIGHT_STAGE:-all}
GATE_A_REPORT=${GATE_A_REPORT:-}
IQA_MODELS=${IQA_MODELS:-liqe,maniqa-pipal,musiq,topiq_nr}
EVAL_IQA_MODELS=${EVAL_IQA_MODELS:-maniqa-pipal,musiq,topiq_nr}
EXPLORERS_DIR=${EXPLORERS_DIR:-}
EXPLORER_ADAPTERS=${EXPLORER_ADAPTERS:-}
EXPLORER_PRESET=${EXPLORER_PRESET:-v1}
case "$EXPLORER_PRESET" in
  v1) ;;
  v2_4axis)
    TOP_K=${TOP_K:-5}
    # An explicitly empty ADAPTER_MIXES disables composition.
    ADAPTER_MIXES=${ADAPTER_MIXES-clean_lift=0.75:0+0.75:3}
    ;;
  *) echo "[ERROR] Unknown EXPLORER_PRESET: $EXPLORER_PRESET" >&2; exit 2 ;;
esac
TOP_K=${TOP_K:-3}
ADAPTER_MIXES=${ADAPTER_MIXES:-}
if [[ ! "$TOP_K" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] TOP_K must be a positive integer" >&2
  exit 2
fi
STOP_AFTER_EXPLORERS=${STOP_AFTER_EXPLORERS:-0}
STAGE1_BACKEND=${STAGE1_BACKEND:-none}
STAGE2_BACKEND=${STAGE2_BACKEND:-q_insight_cmp}
STAGE2_USE_REF=${STAGE2_USE_REF:-1}
STAGE2_ALLOW_TIE=${STAGE2_ALLOW_TIE:-0}
STAGE2_ROI_ZOOM=${STAGE2_ROI_ZOOM:-0}
FORCE_SC_DPO=${FORCE_SC_DPO:-0}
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
BASE_PYTHON=${BASE_PYTHON:-python}
if [[ "$STOP_AFTER_EXPLORERS" != 1 || ( "$SKIP_PREFLIGHT" != 1 && "$PREFLIGHT_STAGE" != liqe ) ]]; then
  if [[ ! -x "$VLM_PYTHON" ]]; then
    echo "[ERROR] Isolated VLM_PYTHON not executable: $VLM_PYTHON (create venv with requirements_vlm.txt or set VLM_PYTHON)" >&2
    exit 2
  fi
fi
PROVENANCE_VARS=(
  LIGHT_STEPS PREF_STEPS PREF_SAVE_EVERY BATCH_SIZE USE_CHECKPOINT REQUIRE_YIELD_GATE REQUIRE_GATE_A
  SKIP_PREFLIGHT PREFLIGHT_STAGE GATE_A_REPORT IQA_MODELS EVAL_IQA_MODELS EXPLORERS_DIR STOP_AFTER_EXPLORERS
  EXPLORER_PRESET EXPLORER_ADAPTERS ADAPTER_MIXES TOP_K
  STAGE1_BACKEND STAGE2_BACKEND STAGE2_USE_REF STAGE2_ALLOW_TIE STAGE2_ROI_ZOOM FORCE_SC_DPO QWEN7B_MODEL
)
source scripts/_common.sh
require_bool_vars AUTO_SHUTDOWN USE_CHECKPOINT REQUIRE_YIELD_GATE REQUIRE_GATE_A SKIP_PREFLIGHT STOP_AFTER_EXPLORERS STAGE2_USE_REF STAGE2_ALLOW_TIE STAGE2_ROI_ZOOM FORCE_SC_DPO
prov_py=("$BASE_PYTHON")
if [[ -x "$VLM_PYTHON" ]]; then
  prov_py+=("$VLM_PYTHON")
fi
provenance "${prov_py[@]}"
if [[ "$STAGE2_BACKEND" == q_insight_cmp ]]; then
  expected_stage2_model="${STAGE2_MODEL:-$Q_INSIGHT_MODEL}"
  expected_stage2_subfolder="${STAGE2_SUBFOLDER-$Q_INSIGHT_SUBFOLDER}"
elif [[ "$STAGE2_BACKEND" == visualquality_r1 ]]; then
  expected_stage2_model="${STAGE2_MODEL:-$VQ_R1_MODEL}"
  expected_stage2_subfolder="${STAGE2_SUBFOLDER:-}"
elif [[ "$STAGE2_BACKEND" == qwen25_vl_7b ]]; then
  expected_stage2_model="${STAGE2_MODEL:-$QWEN7B_MODEL}"
  expected_stage2_subfolder="${STAGE2_SUBFOLDER:-}"
else
  expected_stage2_model="${STAGE2_MODEL:-}"
  expected_stage2_subfolder="${STAGE2_SUBFOLDER:-}"
fi
if [[ "$STOP_AFTER_EXPLORERS" != 1 && "$STAGE1_BACKEND" != none && "$STAGE1_BACKEND" == "$STAGE2_BACKEND" && "$STAGE2_BACKEND" != mock ]]; then
  echo "[ERROR] Incompatible scorer configuration: STAGE1_BACKEND == STAGE2_BACKEND == $STAGE1_BACKEND (use STAGE1_BACKEND=none)" >&2
  exit 2
fi
if [[ "$STOP_AFTER_EXPLORERS" != 1 && "$REQUIRE_GATE_A" == 1 && -z "$GATE_A_REPORT" ]]; then
  echo "[ERROR] Formal preference training requires GATE_A_REPORT (set REQUIRE_GATE_A=0 only for smoke tests)" >&2
  exit 2
fi
if [[ -n "$GATE_A_REPORT" ]]; then
  run gate_a_check "$BASE_PYTHON" - "$GATE_A_REPORT" "$STAGE2_BACKEND" "$expected_stage2_model" "$expected_stage2_subfolder" "$STAGE2_USE_REF" "$STAGE2_ALLOW_TIE" "$STAGE2_ROI_ZOOM" <<'PY'
import json
import sys
from pathlib import Path

p, want_backend, want_model, want_sub, use_ref, allow_tie = (
    Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] != "0", sys.argv[6] == "1",
)
stage2_roi_zoom = sys.argv[7] == "1"
if not p.is_file():
    sys.exit(f"GATE_A_REPORT not found: {p}")
rep = json.loads(p.read_text(encoding="utf8"))
errs = []
if rep.get("v2_verdict") != "GATE_A_7B_V2_PASS":
    errs.append(f"v2_verdict={rep.get('v2_verdict')} != GATE_A_7B_V2_PASS")
if rep.get("shootout") is not False:
    errs.append(f"shootout={rep.get('shootout')} (formal Gate A required)")
if rep.get("backend") == "mock" or rep.get("backend") != want_backend:
    errs.append(f"backend={rep.get('backend')} != {want_backend}")
if not want_model or rep.get("model_id") != want_model:
    errs.append(f"model_id={rep.get('model_id')} != {want_model}")
if (rep.get("subfolder") or "") != want_sub:
    errs.append(f"subfolder={rep.get('subfolder')!r} != {want_sub!r}")
if bool(rep.get("use_ref", True)) != use_ref:
    errs.append(f"use_ref={rep.get('use_ref')} != {use_ref}")
if bool(rep.get("allow_tie", False)) != allow_tie:
    errs.append(f"allow_tie={rep.get('allow_tie')} != {allow_tie}")
if bool(rep.get("roi_zoom", False)) != stage2_roi_zoom:
    errs.append(f"roi_zoom={rep.get('roi_zoom')} != {stage2_roi_zoom}")
if (
    int(rep.get("total_scenes", 0)) < 20
    or int(rep.get("unique_clusters", 0)) < 20
    or int(rep.get("unique_inputs", 0)) < 20
    or int(rep.get("unique_contents", 0)) < 20
    or int(rep.get("unique_units", 0)) < 20
    or int(rep.get("unique_units", 0)) != int(rep.get("total_scenes", 0))
):
    errs.append(
        f"scenes/clusters/inputs/contents/units=({rep.get('total_scenes')},{rep.get('unique_clusters')},"
        f"{rep.get('unique_inputs')},{rep.get('unique_contents')},{rep.get('unique_units')}) invalid (<20 or duplicate units)"
    )
if errs:
    sys.exit(f"Gate A v2 certification mismatch ({p}): " + "; ".join(errs))
PY
fi
if [[ "$SKIP_PREFLIGHT" != 1 ]]; then
  run preflight_gpu env \
    TRAIN_DEVICE="$TRAIN_DEVICE" JUDGE_DEVICE="$JUDGE_DEVICE" \
    MANIFEST="$MANIFEST" CACHE="$CACHE" CROP="$CROP" \
    PREFLIGHT_STAGE="$PREFLIGHT_STAGE" IQA_MODELS="$IQA_MODELS" \
    MAX_NEW_TOKENS="$MAX_NEW_TOKENS" VQ_R1_MODEL="$VQ_R1_MODEL" \
    Q_INSIGHT_MODEL="$Q_INSIGHT_MODEL" Q_INSIGHT_SUBFOLDER="$Q_INSIGHT_SUBFOLDER" \
    QWEN7B_MODEL="$QWEN7B_MODEL" STAGE1_BACKEND="$STAGE1_BACKEND" \
    STAGE2_BACKEND="$STAGE2_BACKEND" STAGE2_MODEL="$expected_stage2_model" \
    STAGE2_SUBFOLDER="$expected_stage2_subfolder" \
    STAGE2_USE_REF="$STAGE2_USE_REF" STAGE2_ALLOW_TIE="$STAGE2_ALLOW_TIE" STAGE2_ROI_ZOOM="$STAGE2_ROI_ZOOM" \
    BASE_PYTHON="$BASE_PYTHON" VLM_PYTHON="$VLM_PYTHON" \
    bash scripts/preflight_gpu.sh "$OUT/preflight_gpu"
fi
run tests "$BASE_PYTHON" -m unittest paretosteer.test_paretosteer -v
run cache "$BASE_PYTHON" -m paretosteer check-pyiqa-cache --models "$IQA_MODELS" --offline --device "$TRAIN_DEVICE"
base=("$BASE_PYTHON" -m paretosteer)
opts=(--cache "$CACHE" --device "$TRAIN_DEVICE" --crop "$CROP")
train_opts=(--batch-size "$BATCH_SIZE")
if [[ "$USE_CHECKPOINT" == 1 ]]; then
  train_opts+=(--use-checkpoint)
fi
explorers="$EXPLORER_ADAPTERS"
light() {
  if [[ -z "$EXPLORERS_DIR" ]]; then
    run "$1" "${base[@]}" train-lora-light "${opts[@]}" "${train_opts[@]}" \
      --steps "$LIGHT_STEPS" --manifest "$MANIFEST" --out "$OUT/$1" \
      --objective "$2" --seed "$3"
  fi
  explorers+="${explorers:+,}${EXPLORERS_DIR:-$OUT}/$1/adapter_final.pt"
}
if [[ -z "$explorers" ]]; then
  if [[ "$EXPLORER_PRESET" == v1 ]]; then
    light exp_light_base liqe 2026
  fi
  light exp_light_clean clean 2027
  light exp_light_contrast contrast 2028
  if [[ "$EXPLORER_PRESET" == v2_4axis ]]; then
    light exp_light_dehaze_vivid dehaze_vivid 2029
    light exp_light_shadow_lift shadow_lift 2030
  fi
fi
mix_opts=()
if [[ -n "$ADAPTER_MIXES" ]]; then
  mix_opts+=(--adapter-mixes "$ADAPTER_MIXES")
fi
run eval_explorers "${base[@]}" eval-adapters "${opts[@]}" --manifest "$MANIFEST" --out "$OUT/eval_explorers" \
  --splits dev --limit "$LIMIT" --pyiqa-models "$EVAL_IQA_MODELS" --require-all-iqa --no-blind-audit \
  --adapters "$explorers"
run mine "${base[@]}" mine-candidates "${opts[@]}" --manifest "$MANIFEST" --out "$OUT/mine" --limit "$LIMIT" \
  --adapters "$explorers" "${mix_opts[@]}" --no-prompt-neighbors --no-tta --adapter-hflips
if [[ "$STOP_AFTER_EXPLORERS" == 1 ]]; then
  echo "[OK] STOP_AFTER_EXPLORERS=1: inspect $OUT/eval_explorers and $OUT/mine before Stage 2 VLM."
  exit 0
fi
if [[ "$STAGE2_BACKEND" == q_insight_cmp ]]; then
  stage2_opts=(--stage2-backend "$STAGE2_BACKEND" --stage2-model "$expected_stage2_model" --stage2-subfolder "$expected_stage2_subfolder")
elif [[ "$STAGE2_BACKEND" == visualquality_r1 || "$STAGE2_BACKEND" == qwen25_vl_7b ]]; then
  stage2_opts=(--stage2-backend "$STAGE2_BACKEND" --stage2-model "$expected_stage2_model")
  if [[ -n "$expected_stage2_subfolder" ]]; then
    stage2_opts+=(--stage2-subfolder "$expected_stage2_subfolder")
  fi
else
  stage2_opts=(--stage2-backend "$STAGE2_BACKEND")
  if [[ -n "$expected_stage2_model" ]]; then
    stage2_opts+=(--stage2-model "$expected_stage2_model")
  fi
  if [[ -n "$expected_stage2_subfolder" ]]; then
    stage2_opts+=(--stage2-subfolder "$expected_stage2_subfolder")
  fi
fi
if [[ "$STAGE2_USE_REF" == 0 ]]; then
  stage2_opts+=(--no-stage2-ref)
fi
if [[ "$STAGE2_ALLOW_TIE" == 1 ]]; then
  stage2_opts+=(--stage2-allow-tie)
fi
if [[ "$STAGE2_ROI_ZOOM" == 1 ]]; then
  stage2_opts+=(--stage2-roi-zoom)
fi
run score "$VLM_PYTHON" -m paretosteer score-queue-7b --queue "$OUT/mine/candidate_queue.jsonl" \
  --out "$OUT/score" --judge-device "$JUDGE_DEVICE" \
  --stage1-backend "$STAGE1_BACKEND" --stage1-model "$VQ_R1_MODEL" \
  "${stage2_opts[@]}" --top-k "$TOP_K" --max-new-tokens "$MAX_NEW_TOKENS"
pairs="$OUT/score/pairs.jsonl"
if [[ ! -s "$pairs" ]]; then
  echo "[ERROR] No training pairs produced in $pairs" >&2
  exit 1
fi
run yield_check "$BASE_PYTHON" -c '
import json, sys
rep = json.loads(open(sys.argv[1], encoding="utf8").read())
print("yield_gate_pass=", rep.get("yield_gate_pass"), "tier1_gate_pass=", rep.get("tier1_gate_pass"),
      "tier2_gate_pass=", rep.get("tier2_gate_pass"), "overall=", rep.get("safe_winner_yield_overall"),
      "per_task=", rep.get("safe_winner_yield_per_task"))
if sys.argv[2] == "1" and (
    rep.get("yield_gate_pass") is not True
    or rep.get("tier1_gate_pass") is not True
    or rep.get("scenes_with_safe_y0_winner", 0) <= 0
):
    sys.exit("Yield/Tier-1 gate failed (set REQUIRE_YIELD_GATE=0 only for smoke tests)")
' "$OUT/score/score_report.json" "$REQUIRE_YIELD_GATE"
tier2_pass=$("$BASE_PYTHON" -c 'import json,sys; print(int(json.load(open(sys.argv[1],encoding="utf8")).get("tier2_gate_pass") is True))' "$OUT/score/score_report.json")
pref_adapters=()
pref() {
  local name=$1 loss=$2; shift 2
  run "$name" "${base[@]}" train-lora-pref "${opts[@]}" "${train_opts[@]}" \
    --steps "$PREF_STEPS" --save-every "$PREF_SAVE_EVERY" --manifest "$pairs" \
    --loss-type "$loss" --out "$OUT/$name" "$@"
  if (( PREF_STEPS > 100 )) && [[ -f "$OUT/$name/adapter_step_100.pt" ]]; then
    pref_adapters+=("${name}_s100=$OUT/$name/adapter_step_100.pt")
  fi
  pref_adapters+=("${name}=$OUT/$name/adapter_final.pt")
}
pref rwr rwr --exclude-unsafe-pairs
pref sc_dpo_win_matched sc_dpo_win --exclude-unsafe-pairs
pref sc_dpo_win sc_dpo_win
if [[ "$tier2_pass" == 1 || "$FORCE_SC_DPO" == 1 ]]; then
  pref sc_dpo sc_dpo
else
  echo "[INFO] Skipping pure sc_dpo (tier2_gate_pass=0; set FORCE_SC_DPO=1 to override)"
fi
run eval "${base[@]}" eval-adapters "${opts[@]}" --manifest "$MANIFEST" --out "$OUT/eval" \
  --splits dev,confirm --limit "$LIMIT" --pyiqa-models "$EVAL_IQA_MODELS" --require-all-iqa \
  --adapters "$explorers" "${pref_adapters[@]}"
