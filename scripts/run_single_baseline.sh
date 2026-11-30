#!/usr/bin/env bash
# Run a single comparison baseline on TMM or TMR (auto-starts & stops local LLM/Embed server).
#
# Usage:
#   bash scripts/run_single_baseline.sh <method_slug> <tmm|tmr> [out_dir]
# Example:
#   bash scripts/run_single_baseline.sh memorag tmr baselines/results_single
#
# Supported <method_slug>:
#   dynamic_rag | memorag | kirag | t2rag | remindrag | hoprag | medgraphrag | hypergraphrag | memgraphrag
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_single_baseline.sh <method_slug> <tmm|tmr> [out_dir]"
  exit 1
fi

METHOD="$1"
DS="$2"
OUT_DIR="${3:-baselines/results_single}"

if [[ "${DS}" == "tmm" ]]; then
  DS_PAIR="tmm:1000"
elif [[ "${DS}" == "tmr" ]]; then
  DS_PAIR="tmr:321"
else
  echo "ERROR: dataset must be 'tmm' or 'tmr', got '${DS}'"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METHODS_FILTER="${METHOD}" DATASETS="${DS_PAIR}" OUT_DIR="${OUT_DIR}"   bash "${PROJECT_ROOT}/scripts/run_baselines_serial.sh"
