# Quantized checkpoints (scaffold — not run in this repo)

No quantized checkpoint is shipped. Producing one requires the base weights and GPUs. Options:

| Goal | Tool | Notes |
|------|------|-------|
| FP8 DeepSeek-V3 | already FP8 upstream (`deepseek-ai/DeepSeek-V3`) | ~700 GB; 8x H200/B200 |
| 4-bit for 8x H100 | community AWQ/INT4 checkpoints, or `llm-compressor` | verify the exact repo and license before use |
| Small MoE test | `Qwen/Qwen3-30B-A3B-FP8` or AWQ variants | single 48-80 GB GPU |

Quantize your own (adjust to your installed llm-compressor version; MoE support varies):

```bash
pip install llmcompressor
python quantization/quantize_fp8.py --model Qwen/Qwen3-30B-A3B --out ./qwen3-30b-a3b-fp8
```

After quantizing, serve it with the same configs (`model:` pointing at the output directory) and
run `eval/run_eval.py` against both the original and quantized endpoints to measure regression.
