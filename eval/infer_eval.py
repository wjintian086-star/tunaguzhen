#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用训练好的 LoRA 对某个 split 做推理，产出 evaluate.py 能读的预测文件。

用法：
  python eval/infer_eval.py --split dev  --out data/predictions-dev-4b-lora.json
  python eval/infer_eval.py --split blind_test --out data/predictions-blind-4b-lora.json
然后：
  python eval/evaluate.py --data data/jev-210-split.jsonl --preds data/predictions-dev-4b-lora.json --split dev
"""
import argparse
import json
import os
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def parse_grade(text):
    """从模型输出里抠出 grade（三档或五档都认），抠不到返回 None"""
    ok = ("优秀", "良好", "及格", "不合格", "恶劣", "好", "一般", "差")
    m = re.search(r'"grade"\s*:\s*"([^"]+)"', text)
    if m:
        g = m.group(1).strip()
        if g in ok:
            return g
    # 兜底：裸词（先长后短，避免「不合格」被「差」类误伤）
    for g in ok:
        if text.strip().startswith(g):
            return g
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:/models/qwen/Qwen3-4B")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "jev-lora-4b"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/jev-210-split.jsonl"))
    ap.add_argument("--system-prompt", default=os.path.join(ROOT, "train/SYSTEM_PROMPT.txt"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/predictions-dev-4b-lora.json"))
    ap.add_argument("--max-new-tokens", type=int, default=64)
    a = ap.parse_args()

    system = open(a.system_prompt, encoding="utf-8").read().strip()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("split") == a.split]
    print("待评样本:", len(rows))

    tok = AutoTokenizer.from_pretrained(a.model)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb,
                                                 device_map="auto")
    model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    out = []
    for i, r in enumerate(rows, 1):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": r["input"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=a.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id
                                 or tok.eos_token_id)
        text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        g = parse_grade(text)
        out.append({"id": r["id"], "pred": g, "raw": text.strip()[:200]})
        if i % 10 == 0:
            print("  %d/%d" % (i, len(rows)), flush=True)

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = sum(1 for o in out if o["pred"])
    print("解析成功 %d/%d -> %s" % (ok, len(out), a.out))


if __name__ == "__main__":
    main()
