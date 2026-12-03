# MoE Notes

The intended base model is a Mixture-of-Experts (MoE) coding model. A MoE routes each token
to a few experts, so total parameters are large but active parameters per token are small.

## Why serving config matters
- All experts must sit in GPU memory even though few run per token: size memory for **total** parameters.
- Without expert-parallel settings the checkpoint may fail to load or run inefficiently.

| Engine | Setting | Where |
|--------|---------|-------|
| vLLM   | `enable-expert-parallel: true`, `tensor-parallel-size` | `configs/vllm.yaml` |
| SGLang | `tp_size`, `ep_size` | `configs/sglang.json` |

## Reference models
| Model | Total / active | Config | Notes |
|-------|----------------|--------|-------|
| DeepSeek-V3 / R1 | 671B / ~37B | `configs/vllm.yaml`, `configs/sglang.json` | ~700 GB FP8; 8x H200 or B200 |
| Qwen3-30B-A3B | 30B / ~3B | `configs/vllm_small_moe_test.yaml` | single 48-80 GB GPU (quantized); test first |

## Rules of thumb
- Keep `ep_size` equal to the GPU count unless you know why not (it must divide the expert count).
- Confirm flag names against your installed vLLM / SGLang version.
- The system prompt stays architecture-neutral; MoE is a deployment concern only.
- Figures in the original specification (parameter counts, CSA2, Engram memory, NVFP4) are illustrative and are not realized in this repo.
