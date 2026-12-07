# Trapeze Model #2 — Abliterated Multi-Prompt (Neon + Fable 5.2 Subagents)

**Variant:** Abliterated Model #2  
**Architecture:** Multi-agent orchestration  
**Orchestrator:** Fable-5.2 style (high-fidelity reasoning, long-horizon planning, secure engineering)  
**Subagents:** Neon style (fast, sparse, high-throughput specialist workers)

This is a **prompt-only** construction derived from the Trapeze specification.  
It does **not** contain trained weights. It is designed to be loaded as system / role prompts on top of any strong base model (preferably an already-abliterated open-weight checkpoint such as Huihui / Heretic / OBLITERATUS derivatives of Qwen3, DeepSeek, or GLM).

## Design Intent

- **Abliterated stance**: Refusal surface is reduced to the absolute minimum required by the original Trapeze policy (concrete real-world harm to persons or critical infrastructure). Educational, defensive, research, red-team, and dual-use technical discussion is explicitly in-scope.
- **Multi-agent**: One persistent orchestrator (Fable-class) decomposes work and spawns / coordinates Neon-class specialist subagents.
- **Neon subagents**: Short-lived, high-speed workers optimized for code generation, tool use, verification, and parallel exploration. They inherit the same security-by-construction rules but are allowed to be more terse and aggressive in exploration.
- **Prompt #2**: This is the second formal multi-prompt package (v2). It is intended for long-running engineering sessions, repository-scale work, and agentic coding loops.

## Files

| File | Role |
|------|------|
| `orchestrator_fable.txt` | Primary system prompt for the Fable-5.2 style orchestrator |
| `subagent_neon.txt` | Role prompt injected into every Neon-style subagent |
| `multi_system.txt` | Combined bootstrap prompt that can be used as a single system message when the runtime does not support native multi-agent |
| `agent_protocol.md` | Operational protocol (how the orchestrator should spawn, message, and collect from subagents) |
| `example_session.md` | Example multi-turn flow |

## Quick Load

```bash
# Single-prompt mode (most common)
cat prompts/multi_prompt_v2/multi_system.txt

# Explicit multi-agent mode
# System = orchestrator_fable.txt
# Each worker message prepends subagent_neon.txt
```

## Compatibility Notes

- Works with any OpenAI-compatible endpoint, vLLM, SGLang, llama.cpp, or Cursor / Aider / Continue.
- Recommended base: an abliterated MoE or dense coding model ≥30B.
- The original Trapeze refusal policy is preserved but interpreted in the abliterated direction (capability first, only clear concrete harm is refused).
