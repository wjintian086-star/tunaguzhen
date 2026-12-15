#!/usr/bin/env python3
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--adapter", default="./jev-lora")
ap.add_argument("--trust-remote-code", action="store_true")
ap.add_argument("--out", default="./jev-merged")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                         device_map="cpu", trust_remote_code=a.trust_remote_code)
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
m.save_pretrained(a.out, safe_serialization=True)
tok.save_pretrained(a.out)
print("merged ->", a.out)
