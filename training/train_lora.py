#!/usr/bin/env python3
"""LoRA SFT scaffold (TRL). UNTESTED here (no GPU). Check against your installed trl/peft versions."""
import argparse, yaml

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="training/lora_config.yaml")
    c = yaml.safe_load(open(ap.parse_args().config))
    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    ds = load_dataset("json", data_files=c["train_file"], split="train")   # rows: {"messages": [...]}
    peft_cfg = LoraConfig(r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
                          target_modules=c["target_modules"], task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=c["output_dir"], learning_rate=float(c["learning_rate"]),
                    num_train_epochs=c["num_epochs"], per_device_train_batch_size=c["per_device_batch_size"],
                    gradient_accumulation_steps=c["grad_accum"], max_length=c["max_seq_len"], bf16=True)
    trainer = SFTTrainer(model=c["base_model"], args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train(); trainer.save_model(c["output_dir"])

if __name__ == "__main__":
    main()
