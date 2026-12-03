#!/usr/bin/env bash
# Start vLLM with a config from configs/. Usage:
#   ./scripts/serve_vllm.sh                              # DeepSeek-V3, 8x GPU node
#   ./scripts/serve_vllm.sh configs/vllm_small_moe_test.yaml
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-${ROOT}/configs/vllm.yaml}"
[[ -f "$CONFIG" ]] || { echo "Error: config not found: $CONFIG" >&2; exit 1; }
command -v vllm >/dev/null || { echo "Error: vllm not installed (pip install vllm)" >&2; exit 1; }
if grep -qE '^api-key:\s*replace-me' "$CONFIG"; then
  echo "Warning: api-key is still 'replace-me'. Edit $CONFIG before exposing the port." >&2
fi
exec vllm serve --config "$CONFIG"
