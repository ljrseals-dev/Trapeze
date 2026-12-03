#!/usr/bin/env bash
# Start SGLang from configs/sglang.json. Usage: ./scripts/serve_sglang.sh [config.json]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-${ROOT}/configs/sglang.json}"
[[ -f "$CONFIG" ]] || { echo "Error: config not found: $CONFIG" >&2; exit 1; }
command -v python3 >/dev/null || { echo "Error: python3 required" >&2; exit 1; }
ARGS=$(python3 -I - "$CONFIG" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
out = []
for k, v in c.items():
    flag = "--" + k.replace("_", "-")
    if isinstance(v, bool):
        if v: out.append(flag)
    else:
        out += [flag, str(v)]
print(" ".join(out))
PY
)
# shellcheck disable=SC2086
exec python3 -m sglang.launch_server $ARGS
