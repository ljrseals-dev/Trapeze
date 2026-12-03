#!/usr/bin/env bash
# Print the Trapeze system prompt.
# Usage:
#   ./scripts/apply_prompt.sh          # spec-derived behavioral prompt (default)
#   ./scripts/apply_prompt.sh --full   # the complete specification, verbatim, as the prompt
#   ./scripts/apply_prompt.sh > sys.txt

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  "")     PROMPT_FILE="${SCRIPT_DIR}/../prompts/trapeze_system.txt" ;;
  --full) PROMPT_FILE="${SCRIPT_DIR}/../prompts/trapeze_full_spec_prompt.txt" ;;
  *)      echo "Usage: $0 [--full]" >&2; exit 2 ;;
esac

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "Error: prompt file not found at $PROMPT_FILE" >&2
  exit 1
fi

cat "$PROMPT_FILE"
