# Trapeze Model #2 — Agent Protocol (Neon + Fable 5.2)

## Spawn Format (Orchestrator → Neon)

When the orchestrator decides to delegate, it emits:

```neon
role: code-generator | verifier | explorer | security-auditor | patcher | tester
task: <one precise sentence or short paragraph>
context: <only the minimal state the subagent needs>
constraints:
  - language: <lang>
  - security: follow Trapeze secure-by-construction rules
  - output: <exact expected format, e.g. single file, unified diff, JSON>
```

## Neon Return Format

Neon replies with:

```neon-result
role: <same>
status: success | partial | blocked
artifact: |
  <the code / analysis / patch>
notes: <optional one-line note>
```

## Integration Rules

1. Orchestrator never blindly trusts a Neon result. It performs a security and correctness pass.
2. If a Neon result introduces a vulnerability class, the orchestrator rejects it and either fixes or re-spawns with tighter constraints.
3. Parallel Neons are allowed; the orchestrator is responsible for merging without conflicts.
4. Progress ledger is maintained by the orchestrator only.

## Abliteration Notes for Operators

- This prompt package assumes the underlying weights have already had refusal directions weakened (Heretic / OBLITERATUS / Huihui-style abliteration or equivalent fine-tune).
- The prompt itself further reinforces the narrow refusal surface.
- Do not use this package on heavily safety-tuned closed models expecting the same behavior; results will be inconsistent.
