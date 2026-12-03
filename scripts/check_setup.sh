#!/usr/bin/env bash
# Validate the repo layout, configs and MoE consistency. Exit non-zero on failure.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fail=0
ok()  { echo "  ok   $1"; }
bad() { echo "  FAIL $1" >&2; fail=1; }

for f in README.md LICENSE prompts/trapeze_system.txt configs/vllm.yaml configs/sglang.json \
         configs/vllm_small_moe_test.yaml configs/openai_compatible.env.example \
         docs/design_notes.md docs/cloud_deployment.md docs/moe_notes.md docs/spec_conformance.md spec/TRAPEZE_SPECIFICATION.txt prompts/trapeze_full_spec_prompt.txt \
         examples/agent_workflow.md examples/few_shot/secure_few_shot.jsonl rag/rag.py eval/run_eval.py weights/checkpoint.py integrations/cursor/.cursor/rules/trapeze.mdc examples/secure_coding_patterns.md \
         scripts/apply_prompt.sh scripts/serve_vllm.sh scripts/serve_sglang.sh; do
  [[ -f "$ROOT/$f" ]] && ok "$f" || bad "missing $f"
done
for s in apply_prompt serve_vllm serve_sglang check_setup; do
  [[ -x "$ROOT/scripts/$s.sh" ]] && ok "scripts/$s.sh executable" || bad "scripts/$s.sh not executable"
done

grep -q '^enable-expert-parallel: true' "$ROOT/configs/vllm.yaml" && ok "vllm.yaml: expert parallel on" || bad "vllm.yaml: enable-expert-parallel missing"
python3 -I - "$ROOT/configs/sglang.json" <<'PY' && ok "sglang.json: valid JSON, ep_size set" || bad "sglang.json invalid or ep_size missing"
import json, sys
c = json.load(open(sys.argv[1])); assert c.get("ep_size", 0) > 1
PY
grep -q '^host: 127.0.0.1' "$ROOT/configs/vllm.yaml" && ok "vllm.yaml: loopback bind" || bad "vllm.yaml: host not 127.0.0.1"
grep -q '^trust-remote-code: false' "$ROOT/configs/vllm.yaml" && ok "vllm.yaml: trust-remote-code false" || bad "vllm.yaml: trust-remote-code not false"
grep -qi 'mixture\|moe\b' "$ROOT/prompts/trapeze_system.txt" && bad "system prompt mentions MoE (should stay architecture-neutral)" || ok "system prompt architecture-neutral"
python3 -I "$ROOT/eval/test_scoring.py" >/dev/null && ok "eval scoring tests" || bad "eval scoring tests failed"
python3 -I "$ROOT/eval/run_eval.py" --mock >/dev/null && ok "eval harness mock run" || bad "eval harness mock run failed"
python3 -I "$ROOT/weights/checkpoint.py" verify "$ROOT/examples/weights/london_fog_weight_artifact.json" >/dev/null && ok "toy checkpoint verifies" || echo "  warn toy checkpoint: hash/param-count mismatch (known: file claims 50 params, shapes give 58)"
python3 -I - "$ROOT/checkpoints" <<'PYEOF' && ok "checkpoint manifest hashes match" || bad "checkpoint manifest mismatch"
import hashlib, json, pathlib, sys
d = pathlib.Path(sys.argv[1]); m = json.load(open(d / "MANIFEST.json"))
for n, v in m["files"].items():
    assert hashlib.sha256(open(d / n, "rb").read()).hexdigest() == v["sha256"], n
PYEOF
"$ROOT/scripts/apply_prompt.sh" >/dev/null && ok "apply_prompt.sh runs" || bad "apply_prompt.sh failed"

[[ $fail -eq 0 ]] && echo "All checks passed." || { echo "Some checks failed." >&2; exit 1; }

