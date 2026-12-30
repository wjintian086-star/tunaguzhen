#!/usr/bin/env python3
"""手机端试训：Qwen3-0.6B LoRA，三档，只用 train split。"""
import json, random, time
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

torch.set_num_threads(8)
BASE = "/root/workspace/models/Qwen3-0.6B"
DATA = "/root/workspace/jev-630.jsonl"
OUT = "/root/workspace/jev-0.6b-3tier-lora"
MAXLEN = 160
EPOCHS = 2
LR = 2e-4
ACCUM = 8
SYSTEM = open("/sdcard/Download/DSH-Go/jev-3tier/SYSTEM_PROMPT.txt", encoding="utf-8").read().strip()


class DS(Dataset):
    def __init__(self, rows, tok):
        self.items = []
        for r in rows:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": r["input"]}],
                tokenize=False, add_generation_prompt=True)
            ans = json.dumps({"grade": r["grade3"], "reason": r["reason"]},
                             ensure_ascii=False, separators=(",", ":"))
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            q = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
            if len(q) >= MAXLEN:
                q = q[:MAXLEN - 1]
            if len(p) + len(q) > MAXLEN:
                p = p[-(MAXLEN - len(q)):] if MAXLEN - len(q) > 0 else []
            self.items.append((p + q, [-100] * len(p) + q))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, lab = self.items[i]
        return {"input_ids": ids, "labels": lab}


def collate(b, pad):
    n = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), n), pad, dtype=torch.long)
    lab = torch.full((len(b), n), -100, dtype=torch.long)
    att = torch.zeros((len(b), n), dtype=torch.long)
    for i, x in enumerate(b):
        m = len(x["input_ids"])
        ids[i, :m] = torch.tensor(x["input_ids"])
        lab[i, :m] = torch.tensor(x["labels"])
        att[i, :m] = 1
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


def main():
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    print(f"train {len(train)} / dev {len(dev)}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    dl = DataLoader(DS(train, tok), batch_size=2, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    model.train()
    step = 0
    for ep in range(EPOCHS):
        t0 = time.time()
        tot = 0.0
        for batch in dl:
            loss = model(**batch).loss
            (loss / ACCUM).backward()
            tot += loss.item()
            step += 1
            if step % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
            if step % 10 == 0:
                print(f"  step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {ep+1}/{EPOCHS} avg {tot/max(1,len(dl)):.4f}", flush=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    json.dump(dev, open("/root/workspace/jev-0.6b-3tier-dev.json", "w"),
              ensure_ascii=False, indent=1)
    print("saved", OUT, flush=True)


main()
