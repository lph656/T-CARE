#!/usr/bin/env bash
# One-click environment setup + backbone model download for T-CARE.
# Usage:
#   bash bootstrap_env.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="${HF_HOME:-/hy-tmp/huggingface_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1

python3 - <<'PY'
import sys
assert sys.version_info >= (3, 10), f"Need Python >= 3.10, got {sys.version}"
print("[Env] Python", sys.version.split()[0])
PY

python3 -m pip install -r "${PROJECT_ROOT}/requirements.txt"
python3 -m pip install --no-deps -e "${PROJECT_ROOT}"

bash "${PROJECT_ROOT}/scripts/download_models.sh"

echo "[Bootstrap] Done. Export the following before running offline experiments:"
echo "  export HF_HOME=${HF_HOME}"
echo "  export HF_HUB_OFFLINE=1"
echo "  export TRANSFORMERS_OFFLINE=1"
