#!/usr/bin/env python3
"""Print an OpenAI-style messages array: system prompt + N few-shot pairs + your question.
Usage: build_messages.py "your question" [--shots 3]   (pipe into curl or your client)"""
import argparse, json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("question"); ap.add_argument("--shots", type=int, default=3)
a = ap.parse_args()
msgs = [{"role": "system", "content": (root / "prompts/trapeze_system.txt").read_text()}]
for line in list(open(root / "examples/few_shot/secure_few_shot.jsonl"))[: a.shots]:
    e = json.loads(line); msgs += [{"role": "user", "content": e["user"]}, {"role": "assistant", "content": e["assistant"]}]
msgs.append({"role": "user", "content": a.question})
print(json.dumps(msgs, indent=2))
