#!/usr/bin/env python3
"""JEV QLoRA 训练（CUDA 8GB 可跑 4B）"""
import argparse, json, os, random
import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TrainingArguments, Trainer, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

SYSTEM = open(os.path.join(os.path.dirname(__file__), "SYSTEM_PROMPT.txt"),
              encoding="utf-8").read().strip()


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", default="jev-dataset.jsonl")
    ap.add_argument("--out", default="./jev-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load(a.data)
    random.seed(42)
    random.shuffle(rows)

    def fmt(r):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": r["input"]}],
            tokenize=False, add_generation_prompt=True)
        ans = json.dumps({"grade": r["grade"], "reason": r["reason"]},
                         ensure_ascii=False, separators=(",", ":"))
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        q = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p) + len(q) > a.maxlen:
            p = p[-(a.maxlen - len(q)):]
        return {"input_ids": p + q, "labels": [-100] * len(p) + q,
                "attention_mask": [1] * (len(p) + len(q))}

    ds = Dataset.from_list([fmt(r) for r in rows])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, quantization_config=bnb, device_map="auto",
        trust_remote_code=True)
    model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="./ckpt", num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=a.lr, warmup_ratio=0.05, lr_scheduler_type="cosine",
        logging_steps=5, save_strategy="epoch", save_total_limit=2,
        bf16=True, optim="paged_adamw_8bit", report_to="none",
        gradient_checkpointing=True, remove_unused_columns=False)

    coll = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    Trainer(model=model, args=args, train_dataset=ds,
            data_collator=coll).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
