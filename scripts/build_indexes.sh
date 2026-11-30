#!/usr/bin/env bash
# Optional: rebuild base HippoRAG 2 indexes for TMM and TMR from scratch.
# Note: Prebuilt indexes are already included in outputs/ so you normally do NOT need to run this.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-/hy-tmp/huggingface_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "[Index] Building HippoRAG 2 index for TMM (synthetic_chain_temporal_v5_200_final) ..."
python3 -u main.py   --dataset synthetic_chain_temporal_v5_200_final   --rag_type hipporag   --llm_name Transformers/Qwen/Qwen2.5-14B-Instruct   --embedding_name Transformers/BAAI/bge-m3   --openie_mode Transformers-offline   --linking_top_k 5   --save_dir outputs/qwen14b_hipporag_v5_final   --detailed_results_file outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json

echo "[Index] Building HippoRAG 2 index for TMR (rmt_v1_1) ..."
python3 -u main.py   --dataset rmt_v1_1   --rag_type hipporag   --llm_name Transformers/Qwen/Qwen2.5-14B-Instruct   --embedding_name Transformers/BAAI/bge-m3   --openie_mode Transformers-offline   --linking_top_k 5   --save_dir outputs/rmt_v1_hipporag   --detailed_results_file outputs/rmt_v1_1_hipporag_detailed.json

echo "[Index] Base HippoRAG 2 indexes built successfully."
