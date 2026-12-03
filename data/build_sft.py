#!/usr/bin/env python3
"""Build data/secure_sft.jsonl (chat format) from few-shot examples + the system prompt."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
system = (root / "prompts/trapeze_system.txt").read_text()
out = root / "data/secure_sft.jsonl"
n = 0
with open(out, "w") as f:
    for line in open(root / "examples/few_shot/secure_few_shot.jsonl"):
        e = json.loads(line)
        f.write(json.dumps({"messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": e["user"]},
                                         {"role": "assistant", "content": e["assistant"]}]}) + "\n"); n += 1
print(f"wrote {n} examples -> {out}")
