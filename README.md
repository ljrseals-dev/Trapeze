<p align="center"><img src="assets/trapeze_logo.png" alt="Trapeze" width="420"></p>

# Trapeze

**Specification + System Prompt for High-Fidelity, Secure Software Engineering**

This repository is **not** a trained large language model.  
It contains a carefully engineered system prompt and supporting materials derived from a formal technical specification, specialized for **correct, secure, maintainable code generation and repository-scale engineering**.

You can use the prompt with any capable open-weight model (DeepSeek-V3/R1, Qwen2.5/3, Llama-3.1/3.3, Gemma-2, Mistral, etc.) through vLLM, SGLang, llama.cpp, Ollama, or any OpenAI-compatible endpoint.

## What This Provides

- A production-oriented system prompt focused on:
  - Correctness first
  - Secure coding patterns (no injection, no hardcoded secrets, safe deserialization, etc.)
  - Readable, maintainable structure
  - Test-driven and verification-oriented workflows
  - Long-horizon agentic coding tasks
- **Model #2 multi-prompt package** (`prompts/multi_prompt_v2/`): abliterated-style Fable-5.2 orchestrator + Neon subagents for multi-agent coding sessions
- Ready-to-use configuration snippets for popular inference engines
- Example secure coding patterns and evaluation notes
- Clear guidance on how to deploy and iterate

## Quick Start

1. Choose a strong base model. A Mixture-of-Experts (MoE) coding model such as DeepSeek-V3 or Qwen3-MoE is the intended target (sparse experts keep per-token compute low); dense 70B+ models also work. For Model #2, an already-abliterated open-weight checkpoint is recommended.
2. Load a system prompt:
   - Classic: `prompts/trapeze_system.txt`
   - Full spec: `prompts/trapeze_full_spec_prompt.txt`
   - **Model #2 (multi-agent)**: `prompts/multi_prompt_v2/multi_system.txt`
3. Serve with vLLM / SGLang / llama.cpp using the configs in `configs/`.
4. Point your coding agent, IDE, or CLI at the endpoint.

```bash
# Example with vLLM (adjust model path)
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/your/moe/model \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 131072
# Then send prompts/trapeze_system.txt as the "system" message from your client.
```

Or use the helpers: `./scripts/check_setup.sh`, then `./scripts/serve_vllm.sh` (full node)
or `./scripts/serve_vllm.sh configs/vllm_small_moe_test.yaml` (small test).

## Repository Layout

```
trapeze/
├── README.md
├── LICENSE
├── spec/
│   └── TRAPEZE_SPECIFICATION.txt     # supplied spec, name set to Trapeze
├── prompts/
│   ├── trapeze_system.txt              # Spec-derived system prompt
│   ├── trapeze_full_spec_prompt.txt    # Full formal specification as prompt
│   └── multi_prompt_v2/                # Model #2: Abliterated multi-agent (Fable + Neon)
│       ├── multi_system.txt            # Single drop-in system prompt
│       ├── orchestrator_fable.txt      # Fable-5.2 style orchestrator
│       ├── subagent_neon.txt           # Neon-style specialist subagent
│       ├── agent_protocol.md           # Spawn / return protocol
│       ├── example_session.md
│       └── README.md
├── configs/
│   ├── vllm.yaml                    # DeepSeek-V3/R1, 8-GPU MoE (expert parallel)
│   ├── vllm_small_moe_test.yaml     # Qwen3-30B-A3B cheap test
│   ├── sglang.json
│   └── openai_compatible.env.example
├── examples/
│   ├── secure_coding_patterns.md
│   ├── agent_workflow.md
│   └── weights/                     # toy MLP weight files (format examples only)
├── scripts/
│   ├── apply_prompt.sh
│   ├── serve_vllm.sh
│   ├── serve_sglang.sh
│   └── check_setup.sh               # validates layout + MoE settings
├── eval/                            # secure-coding eval harness (run_eval.py, tasks/, test_scoring.py)
├── rag/                             # BM25 RAG scaffolding (rag.py)
├── integrations/                    # Cursor, Aider, Continue rule/config files
├── training/                        # LoRA SFT scaffold (untested without GPU)
├── quantization/                    # FP8 quantization scaffold (untested without GPU)
├── nano/                            # trapeze-nano: toy transformer + Anderson/damped loop demo
│   ├── trapeze_nano.py
│   └── anderson_loop.py             # training-free Anderson + damped looping
├── checkpoints/                     # trapeze-nano FP32 + INT8 weights, report, SHA-256 manifest
├── weights/                         # checkpoint verifier + toy INT8 quantizer
├── data/                            # build_sft.py -> secure_sft.jsonl
└── docs/
    ├── design_notes.md
    ├── moe_notes.md
    ├── spec_conformance.md          # how each spec section is applied, and deviations
    └── cloud_deployment.md
```

## Evaluation, Few-Shot, RAG, Editor Rules

```bash
python eval/test_scoring.py                 # scorer self-test
python eval/run_eval.py --mock              # offline harness check
python eval/run_eval.py --base-url http://127.0.0.1:8000/v1 --api-key $KEY --shots 3
python scripts/build_messages.py "question" --shots 3     # system prompt + few-shot messages
python rag/rag.py index . && python rag/rag.py prompt "where is auth handled?"
```
Editor rules for Cursor, Aider and Continue are in `integrations/`. The eval is a regex smoke test for
comparing runs, not a benchmark or a safety certification.

## Weights, Training, Quantization

**Included weights are a toy.** `checkpoints/` holds `trapeze-nano`, an 848K-parameter character-level transformer
trained from scratch on this repo's text, plus its INT8 version. It exists to prove the pipeline; it memorizes its corpus and
is not the Trapeze model. See `checkpoints/README.md` for measured numbers.

No trained weights, adapters or quantized checkpoints are included. `training/` and `quantization/`
are scaffolds you run on rented GPUs (untested here). `weights/` has working tools for the toy
checkpoint format: `checkpoint.py verify` (hash + parameter count) and `quantize_toy.py` (INT8 demo).

## Training-Free Looped Transformer (Anderson + Damped)

`nano/anderson_loop.py` wires **Anderson acceleration** and simple damped residual looping
onto trapeze-nano so you can experiment with the technique used by @atiorh on Parakeet / Whisper / Qwen-ASR
and studied in *Training-Free Looped Transformers* (Chen et al., 2026).

```bash
# Compare normal forward vs damped half-step vs Anderson acceleration
python nano/anderson_loop.py

# Gentler settings
python nano/anderson_loop.py --loops 2 --m 2 --beta 0.6 --alpha 0.5

# Custom prompt
python nano/anderson_loop.py --sample "### User\nWrite a safe file reader\n### Trapeze\n"
```

Key flags:

| Flag | Meaning | Typical value |
|------|---------|---------------|
| `--start / --end` | Loop window (0-based layer indices) | 1 2 (middle of 4 layers) |
| `--loops` | Accelerated iterations | 2–4 |
| `--m` | Anderson history depth | 2–5 |
| `--beta` | Anderson mixing coefficient | 0.5–1.0 |
| `--alpha` | Damped-Euler step size | 0.5 |

**Note:** trapeze-nano is heavily memorized; aggressive looping often raises NLL on this toy.
On real-scale models the same Anderson recipe produced the mixed but sometimes large WER gains
reported by @atiorh. The code is structured so the accelerator can be lifted onto larger models.

## Model #2 — Abliterated Multi-Prompt (Fable 5.2 + Neon Subagents)

Located in `prompts/multi_prompt_v2/`.

- **Orchestrator**: Fable-5.2 style long-horizon planner and integrator.
- **Subagents**: Neon-style fast, sparse specialists (code, verify, explore, audit).
- **Abliterated stance**: Refusal surface narrowed to concrete real-world harm only; defensive, research, educational, and authorized red-team work fully supported.
- **Usage**:
  ```bash
  # Single-prompt mode (recommended)
  cat prompts/multi_prompt_v2/multi_system.txt

  # Explicit roles
  # System = orchestrator_fable.txt
  # Worker turns prepend subagent_neon.txt
  ```
See `prompts/multi_prompt_v2/README.md` and `agent_protocol.md` for the spawn/return format.

## Design Principles (from original specification)

- Efficiency through sparsity: only a fraction of experts is active per token (MoE models; requires expert-parallel serving settings in configs/)
- Fidelity of reasoning: decompose, track, complete
- Security by construction
- Direct, high-signal communication
- Refusal limited to clear real-world harm; defensive and educational cybersecurity work is supported

## Guiding Principles (Scriptural Wisdom for Builders)

These are practical reflections, not doctrine, and they map onto the design rules above.

- **Count the cost** (Luke 14:28): size the GPUs, memory, and expert-parallel setup before committing to an MoE model.
- **Build on rock** (Matthew 7:24-27): tests, verification, and security by construction, not sand.
- **Seek counsel** (Proverbs 15:22): check model output with tests, linters, and human review.
- **Honest weights and measures** (Proverbs 11:1): state plainly what is real and what is illustrative.
- **Guard the gate while you build** (Nehemiah 4:17): keep security in the design; audit `trust-remote-code` and network binding.
- **Let your yes be yes** (Matthew 5:37): be direct, and state uncertainty rather than inventing facts.
- **Do justly, love mercy** (Micah 6:8): refuse real-world harm; support defensive and educational work.
- **Hold the design humbly** (Jonah 4): serve people, not the shade of any one architecture.

## Important Disclaimer

This repository supplies **prompting, configuration, and engineering guidance only**.  
It does **not** contain a usable Trapeze model, adapters, or real quantized checkpoints (only the toy `trapeze-nano` and a 58-parameter toy example in `examples/weights/`, and scaffolds to produce real ones).  
Any claims about parameter counts, architecture, or performance in the source specification are illustrative and not realized here.

## License

MIT License – see LICENSE file.
