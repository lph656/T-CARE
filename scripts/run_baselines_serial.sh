#!/usr/bin/env bash
# Serial, resumable full experiment runner for ALL 9 CCF-A RAG comparison baselines
# on TMR (321 QA) and TMM (1,000 QA) using a single offline GPU (e.g. RTX 4090 48GB).
#
# Automatically starts local_openai_server.py (Qwen2.5-14B-Instruct + BAAI/bge-m3),
# runs each baseline serially from fastest to heaviest with --resume checkpointing,
# generates summary_all9.md / summary_all9.csv, and shuts down the server cleanly on exit.
#
# Usage:
#   # Skip already-completed frozen results in baselines/results_full:
#   bash scripts/run_baselines_serial.sh
#
#   # Fresh full rerun into a new directory without touching frozen results:
#   OUT_DIR=baselines/results_rerun bash scripts/run_baselines_serial.sh
#
#   # Run a subset of baselines or datasets:
#   METHODS_FILTER="dynamic_rag memorag" DATASETS="tmr:321" OUT_DIR=baselines/results_test bash scripts/run_baselines_serial.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-/hy-tmp/huggingface_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OPENAI_API_KEY="EMPTY"
export HIPPORAG_ROOT="${PROJECT_ROOT}"
export COMP_ROOT="${PROJECT_ROOT}/baselines"

PORT="${LOCAL_LLM_PORT:-8000}"
BASE_URL="http://127.0.0.1:${PORT}/v1"
OUT_DIR="${OUT_DIR:-${COMP_ROOT}/results_full}"
LOG_DIR="${LOG_DIR:-${COMP_ROOT}/logs_serial}"
FORCE_RERUN="${FORCE_RERUN:-0}"
METHODS_FILTER="${METHODS_FILTER:-}"
DATASETS="${DATASETS:-tmr:321 tmm:1000}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[Baselines] Stopping local_openai_server (PID ${SERVER_PID})..."
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "============================================================"
echo "[Baselines] Starting offline Qwen2.5-14B-Instruct + BAAI/bge-m3 server on :${PORT}"
echo "[Baselines] HF_HOME=${HF_HOME} | OUT_DIR=${OUT_DIR}"
echo "============================================================"
python3 -u "${COMP_ROOT}/common/local_openai_server.py"   --host 127.0.0.1   --port "${PORT}"   --llm-name "Qwen/Qwen2.5-14B-Instruct"   --embed-name "BAAI/bge-m3"   > "${LOG_DIR}/local_server.log" 2>&1 &
SERVER_PID=$!

echo "[Baselines] Waiting for server /health ..."
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[Baselines] Server healthy after ${i}s!"
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[Baselines] ERROR: local_openai_server exited early! Log tail:"
    tail -n 50 "${LOG_DIR}/local_server.log"
    exit 1
  fi
  sleep 1
done
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null || { echo "[Baselines] Server startup timed out"; exit 1; }

# Ordered from fastest to heaviest for smooth serial execution
METHODS=(
  "dynamic_rag:run_ch4_dynamic_rag.py"
  "memorag:run_ch4_memorag.py"
  "kirag:run_ch4_kirag.py"
  "t2rag:run_ch4_t2rag.py"
  "remindrag:run_ch4_remindrag.py"
  "hoprag:run_ch4_hoprag.py"
  "medgraphrag:run_ch4_medgraphrag.py"
  "hypergraphrag:run_ch4_hypergraphrag.py"
  "memgraphrag:run_ch4_memgraphrag.py"
)

is_complete() {
  local json_path="$1"
  local expected_n="$2"
  python3 - "$json_path" "$expected_n" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    sys.exit(1)
d = json.loads(p.read_text(encoding="utf-8"))
sys.exit(0 if len(d.get("records", [])) >= int(sys.argv[2]) else 1)
PY
}

for entry in "${METHODS[@]}"; do
  slug="${entry%%:*}"
  script="${entry##*:}"

  if [[ -n "${METHODS_FILTER}" ]] && [[ " ${METHODS_FILTER} " != *" ${slug} "* ]]; then
    continue
  fi

  for ds_pair in ${DATASETS}; do
    ds="${ds_pair%%:*}"
    expected_n="${ds_pair##*:}"
    out_json="${OUT_DIR}/${slug}_${ds}.json"
    log_file="${LOG_DIR}/${slug}_${ds}.log"

    if [[ "${FORCE_RERUN}" != "1" ]] && is_complete "${out_json}" "${expected_n}"; then
      echo "[Baselines] SKIP already complete (${expected_n}/${expected_n}): ${out_json}"
      continue
    fi

    echo "============================================================"
    echo "[Baselines] $(date '+%F %T') Running ${slug} on ${ds} (${expected_n} QA, serial)"
    echo "============================================================"
    RESUME_FLAG="--resume"
    if [[ "${FORCE_RERUN}" == "1" ]]; then
      rm -f "${out_json}"
      RESUME_FLAG=""
    fi

    python3 -u "${COMP_ROOT}/adapters/${script}"       --dataset "${ds}"       --top-k 5       ${RESUME_FLAG}       --base-url "${BASE_URL}"       --output "${out_json}" 2>&1 | tee -a "${log_file}"
  done
done

echo "============================================================"
echo "[Baselines] Aggregating comparative summary tables ..."
echo "============================================================"
python3 "${COMP_ROOT}/common/summarize_all9.py"   --results-dir "${OUT_DIR}"   --out-md "${OUT_DIR}/summary_all9.md"   --out-csv "${OUT_DIR}/summary_all9.csv"

echo "[Baselines] ALL SERIAL BASELINE RUNS COMPLETED! Results saved in ${OUT_DIR}."
