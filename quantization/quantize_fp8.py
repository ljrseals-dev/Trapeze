#!/usr/bin/env python3
"""FP8-dynamic quantization via llm-compressor. Requires GPU + `pip install llmcompressor`.
UNTESTED here (no GPU in the build environment); check API against your installed version.
MoE note: keep routers/gates in high precision (ignore list below)."""
import argparse

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype="auto", device_map="auto")
    tok = AutoTokenizer.from_pretrained(a.model)
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC",
                                  ignore=["lm_head", "re:.*mlp.gate$", "re:.*router.*"])
    oneshot(model=model, recipe=recipe)
    model.save_pretrained(a.out); tok.save_pretrained(a.out); print("saved", a.out)

if __name__ == "__main__":
    main()
