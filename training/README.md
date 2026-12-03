# Fine-tuning (scaffold — no trained parameters are shipped)

Status: library imports and trainer/LoRA arguments were verified against the pinned versions on a CPU-only machine. A real training run has not been done (needs a GPU and a base model).

`train_lora.py` runs supervised LoRA fine-tuning on secure-coding chat data. No adapter is included:
training needs GPUs, a base model and a reviewed dataset. The seed dataset (`data/secure_sft.jsonl`)
is small and for format/pipeline testing only; do not expect it to change model behavior much.

```bash
python data/build_sft.py                      # builds data/secure_sft.jsonl from few-shot examples
pip install -r requirements-train.txt     # versions verified to match train_lora.py's API
python training/train_lora.py --config training/lora_config.yaml
```

Then serve with vLLM `--enable-lora --lora-modules trapeze-lora=./out/lora` and run `eval/run_eval.py`
before and after. MoE caution: LoRA on expert layers is memory-heavy; the default config targets attention only.
