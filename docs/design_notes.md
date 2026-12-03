# Design Notes

## Origin

This repository is derived from a formal technical specification written in the style of late-20th-century systems documentation. The original document described an ambitious Mixture-of-Experts architecture with large context and strong coding + cybersecurity capabilities. 

Because training or distributing actual model weights at that scale is outside the scope of this project, the specification was reduced to its actionable core: a high-quality system prompt focused on correct and secure software engineering, plus supporting configuration and documentation.

## What Was Kept

- Emphasis on correctness, security-by-construction, and maintainability
- Preference for decomposition and long-horizon task completion
- Direct, high-signal communication style
- Support for defensive and educational cybersecurity discussion
- Clear refusal boundary limited to clear real-world harm

## MoE Assumption

The intended base is a Mixture-of-Experts model. Sparse activation is why the serving configs enable expert parallelism (`enable-expert-parallel` in vLLM, `ep_size` in SGLang). Without MoE-aware settings an MoE checkpoint may fail to load or run inefficiently. The system prompt itself is architecture-agnostic text and does not mention MoE.

## What Was Removed or Clarified

- Specific parameter counts and performance numbers (these are not realized here); the MoE architecture is retained as a deployment assumption, not a claim about this repo
- Claims of native multimodality or particular quantization schemes
- Any implication that this repository itself contains a trained model

## Intended Use

Pair the system prompt with a capable base model and serve it via standard inference engines. The prompt works best with models already strong at coding (70B+ class recommended for complex repository work).

## Future Extensions

Possible useful additions (not included in this minimal release):

- Evaluation harness focused on secure coding benchmarks
- Few-shot examples of preferred secure patterns
- Integration templates for popular coding agents (Aider, Continue, Cursor rules, etc.)
- Lightweight retrieval-augmented generation (RAG) over a project’s own codebase

Contributions that stay within the “prompt + tooling” scope are welcome.
