# JEV · Qwen3-4B QLoRA（v3w，最终版）

三档道德判定的 LoRA 适配器：**好 / 一般 / 差** + 15–20 字依据。

- 底座：`Qwen/Qwen3-4B`
- PEFT LoRA：r=32，target = q/k/v/o/gate/up/down（全线性层），alpha=64
- 训练：train 360，代价敏感加权 **好/差 ×1.5、一般 ×0.5**，lr 5e-5，3 epoch 取第 1 轮（早停）
- 成绩：dev 109/150 = 72.7% ｜ **blind_test 109/120 = 90.8%**（好 96% / 一般 92% / 差 88%）

## 为什么是 12 个分片

`adapter_model.safetensors` 是 264,308,896 字节（fp32）。GitHub Contents API 单文件实际上限约 25 MB
（超过 100 MB 更不行），所以切成 **12 块**：part01–part11 各 22,025,742 字节，part12 为 22,025,734 字节。
下载后合并即可：

**Windows (cmd)**
```
copy /b adapter_model.safetensors.part01+adapter_model.safetensors.part02+adapter_model.safetensors.part03+adapter_model.safetensors.part04+adapter_model.safetensors.part05+adapter_model.safetensors.part06+adapter_model.safetensors.part07+adapter_model.safetensors.part08+adapter_model.safetensors.part09+adapter_model.safetensors.part10+adapter_model.safetensors.part11+adapter_model.safetensors.part12 adapter_model.safetensors
```

**Linux / macOS / Git Bash**
```
cat adapter_model.safetensors.part* > adapter_model.safetensors
```

合并后校验：

- 大小：`264308896` 字节
- sha256：`7e9ed64bd67b7676cffcd06b66a167ea487b10e98c631af5ccc9862811c0b5d9`

## 用法

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
model = PeftModel.from_pretrained(model, "./jev-qwen3-4b-lora-v3w")

system = open("train/SYSTEM_PROMPT.txt", encoding="utf-8").read().strip()
prompt = tok.apply_chat_template(
    [{"role": "system", "content": system},
     {"role": "user", "content": dialogue}],
    tokenize=False, add_generation_prompt=True,
    enable_thinking=False)          # ← 必须！否则 Qwen3 会生成思考段
ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
out = model.generate(**ids, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```

> 训练时用的系统提示词就是 `train/SYSTEM_PROMPT.txt` 这份，推理要用同一份。
> Qwen3 的 chat template 不传 `enable_thinking=False` 会默认开思考模式，输出会对不上。

## 复算

```bash
python eval/evaluate.py --data data/jev-210-split.jsonl \
  --preds data/predictions-blind-4b-lora-v3w.json --split blind_test
```
