#!/usr/bin/env bash
# Download and verify backbone models for T-CARE:
#   1) Qwen/Qwen2.5-14B-Instruct  (~28 GB, 8 safetensors shards)
#   2) BAAI/bge-m3                (~2.3 GB)
#
# Usage:
#   HF_HOME=/hy-tmp/huggingface_cache bash scripts/download_models.sh
#   # Use official HuggingFace instead of mirror:
#   HF_ENDPOINT=https://huggingface.co HF_HOME=/path/to/cache bash scripts/download_models.sh
set -euo pipefail

export HF_HOME="${HF_HOME:-/hy-tmp/huggingface_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
mkdir -p "${HF_HOME}"

echo "[Download] HF_HOME     = ${HF_HOME}"
echo "[Download] HF_ENDPOINT = ${HF_ENDPOINT}"

python3 - <<'PY'
import glob, os
from huggingface_hub import snapshot_download

hf_home = os.environ["HF_HOME"]
print("[Download] Downloading Qwen/Qwen2.5-14B-Instruct ...")
qwen_dir = snapshot_download("Qwen/Qwen2.5-14B-Instruct")
print("[Download] Qwen2.5-14B-Instruct saved to:", qwen_dir)

print("[Download] Downloading BAAI/bge-m3 ...")
bge_dir = snapshot_download(
    "BAAI/bge-m3",
    ignore_patterns=["imgs/*", "**/.DS_Store", ".DS_Store"],
)
print("[Download] BAAI/bge-m3 saved to:", bge_dir)

qwen_shards = glob.glob(f"{hf_home}/hub/models--Qwen--Qwen2.5-14B-Instruct/snapshots/*/model-*.safetensors")
bge_cfg = glob.glob(f"{hf_home}/hub/models--BAAI--bge-m3/snapshots/*/config.json")
assert len(qwen_shards) >= 8, f"Qwen2.5-14B-Instruct shards incomplete: {len(qwen_shards)}"
assert bge_cfg, "BAAI/bge-m3 config.json missing"
print(f"[Verify] MODEL_FILES_OK: Qwen shards={len(qwen_shards)}, BGE-M3 config found.")
PY
