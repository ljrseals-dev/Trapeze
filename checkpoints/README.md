# Checkpoints: trapeze-nano (toy)

These are real trained parameters, but of a toy: an 847,872-parameter, 4-layer character-level
transformer trained for 600 steps on ~9 KB of this repo's own text (system prompt, few-shot answers,
example docs). It is **not the Trapeze model** and cannot do coding tasks.

| File | What |
|---|---|
| `trapeze-nano.safetensors` | FP32 weights (3.4 MB) |
| `trapeze-nano.json` | config + character vocabulary |
| `trapeze-nano-int8.safetensors` | per-channel INT8 Linear weights + FP32 scales (1.0 MB, 3.3x smaller) |
| `quantization_report.json` | loss before/after INT8 (identical batches) |
| `MANIFEST.json` | SHA-256 + size of each file |

## Measured (CPU, this sandbox)
- Train loss 0.17; held-out val loss 5.09 (started 3.77; best ~2.61 at step ~100). Val loss rose after step ~100: the model
  **memorizes** the corpus, which is expected with 9 KB of data. Sampling the SQLite prompt from its training data gives a
  garbled copy of the memorized answer (right structure, character errors); unseen prompts give gibberish.
- INT8 (per-channel, Linear weights): loss 0.72650 -> 0.72651 (+0.00001) on identical batches of the training corpus, so
  quantization is nearly lossless here. This measures damage on seen text only; it says nothing about new text.
  (An earlier draft reported +0.069; that compared different random batches and was noise. Fixed in `quantize`.)

## Reproduce
```bash
python nano/trapeze_nano.py train --steps 600    # ~5 min on 2 CPU cores
python nano/trapeze_nano.py quantize
python nano/trapeze_nano.py manifest
sha256sum -c <(python -c "import json;[print(v['sha256'],' checkpoints/'+k) for k,v in json.load(open('checkpoints/MANIFEST.json'))['files'].items()]")
```
Training is seeded, but results can differ across torch versions and hardware.

## What a real Trapeze checkpoint needs
A pretrained MoE base (e.g. DeepSeek-V3 or Qwen3-30B-A3B) downloaded on a GPU node, then `training/` (LoRA) and
`quantization/`. This sandbox cannot download base models (model hubs are blocked) and has no GPU.
