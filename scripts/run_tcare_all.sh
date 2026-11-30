#!/usr/bin/env bash
# Serial, resumable runner for ALL T-CARE experiments:
#   1. TMM main arms (Baseline M1, +TCER, +TEA, T-CARE full)
#   2. TMM 9-arm internal ablations (E1-E3, B1-B3, A1-A3)
#   3. TMR 4-type evaluation (M1, +TCER, +TEA, T-CARE)
#   4. Efficiency & context-budget sensitivity benchmarks (Sec 4.3.5)
#   5. Summary table regeneration
#
# Usage:
#   # Skip already-completed frozen outputs in outputs/:
#   bash scripts/run_tcare_all.sh
#
#   # Run fresh into a separate output directory without touching frozen outputs/:
#   OUT_DIR=outputs_rerun bash scripts/run_tcare_all.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-/hy-tmp/huggingface_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

OUT_DIR="${OUT_DIR:-outputs}"
FORCE_RERUN="${FORCE_RERUN:-0}"
mkdir -p "${OUT_DIR}"

TMM_DATASET="synthetic_chain_temporal_v5_200_final"
TMM_INDEX="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final"
TMM_BASELINE="outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json"
TMM_TCER="outputs/tcer_v5_full.json"

TMR_DATASET="rmt_v1_1"
TMR_INDEX="outputs/rmt_v1_hipporag_rmt_v1"
TMR_ANCHORS="outputs/rmt_v1_1_anchors.json"

is_valid_json() {
  local path="$1"
  [[ -s "$path" ]] || return 1
  python3 - "$path" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    json.load(f)
PY
}

run_step() {
  local name="$1"
  local output="$2"
  shift 2
  if [[ "${FORCE_RERUN}" != "1" ]] && is_valid_json "$output"; then
    echo "[T-CARE] SKIP ${name}: valid output already exists at ${output}"
    return 0
  fi
  echo
  echo "==================== [T-CARE] ${name} ===================="
  echo "+ $*"
  "$@" 2>&1 | tee "${OUT_DIR}/${name}.log"
}

echo "[T-CARE] Full experiment suite started at $(date -Is) (OUT_DIR=${OUT_DIR})"

# 1. TMM fresh main arms (Baseline HippoRAG 2, +TCER, +TEA, T-CARE)
run_step ch4_tmm_M1_fresh "${OUT_DIR}/ch4_tmm_M1_fresh.json"   python3 -u reproduce/run_ch4_tmm_fresh_baselines.py   --arm M1-fresh --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"   --batch-size 5 --output "${OUT_DIR}/ch4_tmm_M1_fresh.json"

run_step ch4_tmm_TCER_fresh "${OUT_DIR}/ch4_tmm_TCER_fresh.json"   python3 -u reproduce/run_ch4_tmm_fresh_baselines.py   --arm TCER-fresh --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"   --batch-size 5 --output "${OUT_DIR}/ch4_tmm_TCER_fresh.json"

run_step ch4_tmm_TEA "${OUT_DIR}/ch4_tmm_TEA.json"   python3 -u reproduce/tcer2/run_ch4_tmm_unified.py   --arm TEA --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"   --baseline-results "${TMM_BASELINE}" --tcer-results "${TMM_TCER}"   --batch-size 5 --output "${OUT_DIR}/ch4_tmm_TEA.json"

run_step ch4_tmm_TCER_TEA "${OUT_DIR}/ch4_tmm_TCER_TEA.json"   python3 -u reproduce/tcer2/run_ch4_tmm_unified.py   --arm 'TCER+TEA' --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"   --baseline-results "${TMM_BASELINE}" --tcer-results "${TMM_TCER}"   --batch-size 5 --output "${OUT_DIR}/ch4_tmm_TCER_TEA.json"

# 2. TMM 9-arm internal ablations
run_tmm_ablation() {
  local name="$1"
  shift
  run_step "ch4_ab_${name}" "${OUT_DIR}/ch4_ab_${name}.json"     python3 -u reproduce/tcer2/run_anchored_expansion.py     --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"     --baseline-results "${TMM_BASELINE}" --tcer-results "${TMM_TCER}"     --all --batch-size 5 --output "${OUT_DIR}/ch4_ab_${name}.json" "$@"
}

run_tmm_ablation E1_A_only       --no-expansion --pin both
run_tmm_ablation E2_B_only       --mode m1-expand --scope on
run_tmm_ablation E3_A_plus_B     --scope on
run_tmm_ablation B1_no_temporal  --scope on --label-policy oldest
run_tmm_ablation B2_no_scope     --scope off
run_tmm_ablation B3_no_anchor    --scope on --anchor question-drug
run_tmm_ablation A1_bridge_only  --no-expansion --pin bridge
run_tmm_ablation A2_label_only   --no-expansion --pin label
run_tmm_ablation A3_no_pin       --no-expansion --pin none

# 3. TMR all-4-type evaluation (M1=Baseline, A=+TCER, B=+TEA, A+B=T-CARE)
for arm in "M1" "A" "B" "A+B"; do
  tag="${arm//+/p}"
  run_step "ch4_rmt_v11_alltypes_${tag}" "${OUT_DIR}/ch4_rmt_v11_alltypes_${tag}.json"     python3 -u reproduce/run_ch4_rmt_all_types.py     --arm "${arm}" --dataset "${TMR_DATASET}" --index-dir "${TMR_INDEX}"     --anchors "${TMR_ANCHORS}" --batch-size 5     --output "${OUT_DIR}/ch4_rmt_v11_alltypes_${tag}.json"
done

# 4. Efficiency & budget sensitivity benchmarks (Sec 4.3.5)
run_step ch4_efficiency_selection "${OUT_DIR}/ch4_efficiency_selection.json"   python3 -u reproduce/benchmark_ch4_efficiency.py   --dataset "${TMM_DATASET}" --index-dir "${TMM_INDEX}"   --limit 100 --candidate-budgets 50,100,200   --output "${OUT_DIR}/ch4_efficiency_selection.json"

run_step ch4_sec435_budget_latency "${OUT_DIR}/ch4_sec435_budget_latency.json"   python3 -u reproduce/run_ch4_sec435_supplement.py   --budgets 3,5,8 --arms M1,TCER+TEA --limit 200   --output "${OUT_DIR}/ch4_sec435_budget_latency.json"

echo "[T-CARE] ALL EXPERIMENTS DONE at $(date -Is)"
