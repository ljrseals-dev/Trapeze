# Trapeze: Specification Conformance

Source: `spec/TRAPEZE_SPECIFICATION.txt` (Revision 1.0, 31 Oct 2026). It is the supplied
MODEL_SPECIFICATION.txt with the only change `[MODEL_NAME]` -> `Trapeze`.

| Spec section | Where it is applied |
|---|---|
| 1.1 Designation | Name `Trapeze` everywhere: prompt, served model name, configs, rules, eval |
| 1.3 Design philosophy (a-e) | `prompts/trapeze_system.txt`, "Design Principles" |
| 3.2 Sampling (temp 1.0, top_p 1.0) | `configs/openai_compatible.env.example` (evals override to 0 for determinism) |
| 3.3 Output style | prompt section 8 |
| 4.1-4.9 Behavioral rules | prompt sections 1-7, 9 (verbatim intent; 4.4 extended with path traversal, weak crypto, input validation, incremental work) |
| 5.1-5.3 Operational parameters | prompt sections 10-12 |
| 6.2 Spec doubles as the system prompt | `prompts/trapeze_full_spec_prompt.txt` / `scripts/apply_prompt.sh --full` |
| 2.x Architecture (MoE) | Deployment only: `configs/vllm.yaml`, `configs/sglang.json`, `docs/moe_notes.md` |

## Deliberate deviations
- **Default prompt omits sections 2 and 3.1 claims** (1M-token context, native multimodality, CSA2, ~550-760B parameters,
  NVFP4 heritage). A served open-weight model does not have these properties here (configs use 65,536 tokens, text only),
  and telling the model it has them would make it state false things. Spec 5.1 ("approaching one million tokens") and 4.6
  (multimodal handling) are therefore left out of the default prompt.
- **`--full` prompt includes everything**, as spec 6.2 intends. Use it only if your deployed model really matches the spec
  (or you accept that it may repeat the spec's claims).
- Spec 3.2 asks for max generation >= 256,000 tokens; the shipped context is 65,536, so that cannot be met without a larger
  context and more KV-cache memory.
- Parameter counts and architecture in the spec are illustrative; this repo ships no weights.
