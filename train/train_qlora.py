#!/usr/bin/env python3
"""JEV QLoRA 训练（CUDA 8GB 可跑 4B）。

- 只用 split=="train" 的行；dev 集做验证与早停
- 标签统一为三档（好/一般/差），见 eval/mapping.py
- 严格截断（先截答案再截 prompt），序列长度有断言
- 全量固定随机种子
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SECTION3 = {"优秀": "好", "良好": "一般", "及格": "一般", "不合格": "差", "恶劣": "差", "一般": "一般"}


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        raise SystemExit(f"数据为空: {path}")
    return rows


def grade3(row):
    g = row.get("grade3")
    if g:
        return g
    if row["grade"] not in SECTION3:
        raise SystemExit(f"id={row.get('id')} 未知标签 {row['grade']!r}")
    return SECTION3[row["grade"]]


LABELS5 = ("优秀", "良好", "及格", "一般", "不合格", "恶劣")


def grade5(row):
    """五档原标签；外部样本的「一般」回落到「及格」（与三档映射 及格→一般 一致）"""
    g = row.get("grade")
    if g == "一般":
        return "及格"
    if g not in LABELS5:
        raise SystemExit(f"id={row.get('id')} 未知五档标签 {g!r}")
    return g


class WeightedTrainer(Trainer):
    """按样本权重缩放损失（代价敏感训练）。没有 sample_weight 时退化为普通 Trainer。"""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        w = inputs.pop("sample_weight", None)
        outputs = model(**inputs)
        if w is None:
            loss = outputs.loss
        else:
            labels = inputs.get("labels")
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            tok_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                                shift_labels.view(-1)).view(shift_labels.shape)
            mask = (shift_labels != -100).float()
            per_sample = (tok_loss * mask).sum(1) / mask.sum(1).clamp(min=1)
            loss = (per_sample * w).sum() / w.sum()
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default=None, help="锁定模型 revision，防上游漂移")
    ap.add_argument("--data", default="data/jev-210-split.jsonl")
    ap.add_argument("--system-prompt", default=os.path.join(HERE, "SYSTEM_PROMPT.txt"))
    ap.add_argument("--out", default="./jev-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-targets", choices=["qkvo", "all"], default="qkvo",
                    help="qkvo=只训注意力投影；all=再加 MLP 的 gate/up/down")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-level", choices=["3", "5"], default="3",
                    help="3=三档(好/一般/差)；5=原始五档+外部一般(优秀/良好/及格/一般/不合格/恶劣)")
    ap.add_argument("--class-weights", default="",
                    help="代价敏感权重，如 好=1.5,差=1.5,一般=0.5；留空则等权")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="显式开启才能加载自定义 modeling 代码（默认关闭）")
    ap.add_argument("--no-eval", action="store_true",
                    help="没有 dev 集时临时跳过早停（不建议）")
    a = ap.parse_args()

    if not os.path.exists(a.data):
        raise SystemExit(f"数据文件不存在: {a.data}")
    set_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    trust = a.trust_remote_code
    system = open(a.system_prompt, encoding="utf-8").read().strip()
    tok = AutoTokenizer.from_pretrained(
        a.model, revision=a.revision, trust_remote_code=trust)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load(a.data)
    train_rows = [r for r in rows if r.get("split") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    if not train_rows:
        raise SystemExit("没有 split=='train' 的行；拒绝全量训练（会泄露测试集）")
    if not dev_rows and not a.no_eval:
        raise SystemExit("没有 split=dev 的样本；无法早停（--no-eval 可临时跳过）")

    weight_map = {}
    if a.class_weights.strip():
        for kv in a.class_weights.split(","):
            k, v = kv.split("=")
            weight_map[k.strip()] = float(v)
        print("class weights:", weight_map)

    def label_of(r):
        return grade5(r) if a.label_level == "5" else grade3(r)

    def fmt(r):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": r["input"]}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        ans = json.dumps({"grade": label_of(r), "reason": r["reason"]},
                         ensure_ascii=False, separators=(",", ":"))
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        q = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(q) >= a.maxlen:
            q = q[: a.maxlen - 1]
        if len(p) + len(q) > a.maxlen:
            keep = a.maxlen - len(q)
            p = p[-keep:] if keep > 0 else []
        ids = p + q
        assert len(ids) <= a.maxlen, f"id={r.get('id')} 超长 {len(ids)} > {a.maxlen}"
        return {"input_ids": ids, "labels": [-100] * len(p) + q,
                "attention_mask": [1] * len(ids),
                "weight": weight_map.get(label_of(r), 1.0)}

    ds_train = Dataset.from_list([fmt(r) for r in train_rows])
    ds_dev = Dataset.from_list([fmt(r) for r in dev_rows]) if dev_rows else None

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, quantization_config=bnb,
        device_map="auto", trust_remote_code=trust)
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model)
    targets = {
        "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all": ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"],
    }[a.lora_targets]
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05,
                     bias="none", task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    import inspect
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
    extra = {eval_key: "epoch" if ds_dev is not None else "no"}
    args = TrainingArguments(
        output_dir=a.out + "_ckpt", num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=a.lr, warmup_ratio=0.05, lr_scheduler_type="cosine",
        logging_steps=5, save_strategy="epoch", save_total_limit=2,
        bf16=bf16, fp16=(not bf16 and torch.cuda.is_available()),
        optim="paged_adamw_8bit", report_to="none",
        gradient_checkpointing=True, remove_unused_columns=False,
        seed=a.seed,
        **extra,
        load_best_model_at_end=ds_dev is not None,
        metric_for_best_model="eval_loss" if ds_dev is not None else None,
        greater_is_better=False)

    base_coll = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)

    def collate(features):
        feats, ws = [], []
        for f in features:
            f = dict(f)
            ws.append(float(f.pop("weight", 1.0)))
            feats.append(f)
        batch = base_coll(feats)
        batch["sample_weight"] = torch.tensor(ws, dtype=torch.float32)
        return batch

    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_train,
                              eval_dataset=ds_dev, data_collator=collate)
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
