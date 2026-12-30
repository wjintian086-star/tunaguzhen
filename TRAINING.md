# 训练指南 · 从零复现 4B QLoRA

> 这份文档记录「吐纳归真」三档判断层的完整训练过程：环境、数据、每一条训练命令、评测方式、耗时与踩坑。
> 所有命令都是本机（RTX 5050 Laptop 8GB）实测跑过的。

---

## 0. 结果速览（dev 150 / blind 120）

| 版本 | 数据 | 关键配置 | dev 准确率 | 说明 |
|---|---|---|---|---|
| 提示词基线 v1 | — | 三档提示词，不训练 | 68.7% (103/150) | 有偏（dev 被提示词调过） |
| QLoRA v1 | train 360 | r16 · qkvo · lr 1e-4 | 68.0% (102/150) | 无提升 |
| QLoRA v2 | train 360 | r32 · 全线性 · lr 5e-5 | 70.0% (105/150) | |
| **QLoRA v3w（最终版）** | train 360 | 同上 + 加权（好/差×1.5，一般×0.5） | **72.7% (109/150)** | 好 67% / 一般 60% / 差 84% |
| QLoRA 五档 | train 360 | 五档输出（优秀/良好/及格/不合格/恶劣） | 折回三档 71.3% | 五档 exact 51.3%，学不会「良好」 |
| QLoRA v4 | train 1560 | v3w 配置 + 1200 条边界数据 | 72.7% (109/150) | 与 v3w 打平 |
| QLoRA v5 | train 1560 | 好权重提到 2.0，1 epoch | 70.7% (106/150) | |
| **blind 盲测（v3w）** | blind 120 | — | **90.8% (109/120)** | 好 96% / 一般 92% / 差 88% |

> 注：dev 150 被提示词反复调过、题目偏难；blind 120 更干净、三档均衡（各 24）。**90.8% 才是无偏泛化**。
> blind 已于 2026-12-22 解封一次——**已作废，不要再拿它调模型**，新评测要造新数据。

---

## 1. 环境要求

本机实测（Windows 11，RTX 5050 Laptop 8GB，sm_120）：

| 组件 | 版本 |
|---|---|
| Python | 3.10.11 |
| torch | 2.14.0.dev + cu130（CUDA 可用） |
| transformers | 5.12.1 |
| peft | 0.19.1 |
| bitsandbytes | 0.51.0（4-bit QLoRA 必需） |
| datasets / accelerate | 5.0.0 / 1.14.0 |
| 磁盘 | Qwen3-4B ≈ 7.6 GB + adapter ≈ 250 MB |

安装：

```bash
pip install -r train/requirements.txt      # torch>=2.1 等上下限见文件
# torch 要装带 CUDA 的版本（按显卡选 cu12x / cu13x wheel）
```

## 2. 拿底座模型

```bash
# 魔搭（国内快）
modelscope download --model Qwen/Qwen3-4B --local_dir D:/models/qwen/Qwen3-4B
# 或 HuggingFace
huggingface-cli download Qwen/Qwen3-4B --local-dir ./Qwen3-4B
```

## 3. 数据

| 文件 | 内容 |
|---|---|
| `data/jev-210-split.jsonl` | **630 条**：train 360 / dev 150 / blind_test 120（三档标签 `grade3`） |
| `data/jev-1830-split.jsonl` | 1560 train（360 + 1200 边界）+ dev + blind |
| `data/jev-train-boundary-v1.jsonl` | 1200 条边界数据（外部模型生成，含 357 组对比对） |

字段：`id, scene, input, grade(五档原标签), grade3(三档), reason, split`
三档映射唯一来源：`eval/mapping.py`（好=优秀；一般=良好+及格+外部一般；差=不合格+恶劣）

训练只用 `split == "train"` 的行；**dev 用于早停，blind 不碰**。

## 4. 训练命令（逐版）

都在仓库根目录跑。`--model` 可给本地路径或 HF repo id。

```bash
# v1（68.0%）
python train/train_qlora.py --data data/jev-210-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 3 --lr 1e-4 --lora-r 16 --lora-targets qkvo --out ./jev-lora-4b

# v2（70.0%）
python train/train_qlora.py --data data/jev-210-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 3 --lr 5e-5 --lora-r 32 --lora-targets all --out ./jev-lora-4b-v2

# v3w（72.7% · 最终版）
python train/train_qlora.py --data data/jev-210-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 3 --lr 5e-5 --lora-r 32 --lora-targets all \
  --class-weights "好=1.5,差=1.5,一般=0.5" --out ./jev-lora-4b-v3w

# v4（1560 条 · 72.7%）
python train/train_qlora.py --data data/jev-1830-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 3 --lr 5e-5 --lora-r 32 --lora-targets all \
  --class-weights "好=1.5,差=1.5,一般=0.5" --out ./jev-lora-4b-v4

# v5（好权重 2.0 · 70.7%）
python train/train_qlora.py --data data/jev-1830-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 1 --lr 5e-5 --lora-r 32 --lora-targets all \
  --class-weights "好=2.0,差=1.5,一般=0.5" --out ./jev-lora-4b-v5

# 五档实验（51.3% exact / 折三档 71.3%）
python train/train_qlora.py --data data/jev-210-split.jsonl --model Qwen/Qwen3-4B \
  --epochs 3 --lr 5e-5 --lora-r 32 --lora-targets all \
  --label-level 5 --system-prompt train/SYSTEM_PROMPT_5tier.txt --out ./jev-lora-4b-5t
```

### 训练超参（写死在脚本里的）

| 项 | 值 |
|---|---|
| 量化 | 4-bit NF4，double quant，bf16 计算 |
| LoRA | r=16/32，alpha=2r，dropout 0.05，`qkvo` 或 `all`（+gate/up/down） |
| batch | per_device=1，grad_accum=8 |
| 优化 | paged_adamw_8bit，cosine，warmup 5% |
| 其他 | gradient_checkpointing，maxlen 512，seed 42 |
| 模型选择 | 每 epoch 评 eval_loss，`load_best_model_at_end`（各版实际最佳都是第 1 轮） |

### 参数说明

| 参数 | 用途 |
|---|---|
| `--data` | 数据 jsonl（只用 split==train） |
| `--model` | 底座（`Qwen/Qwen3-4B` 或本地路径） |
| `--epochs / --lr / --maxlen / --seed` | 常规 |
| `--lora-r` / `--lora-targets qkvo|all` | LoRA 大小与目标层 |
| `--class-weights "好=1.5,差=1.5,一般=0.5"` | 代价敏感加权（按样本缩放 token 级 CE） |
| `--label-level 3|5` | 三档 / 五档输出 |
| `--system-prompt` | 系统提示词文件（三档用 `train/SYSTEM_PROMPT.txt`） |
| `--no-eval` | 没有 dev 时才用（不建议） |

## 5. 评测

```bash
# dev
python eval/infer_eval.py --split dev --adapter ./jev-lora-4b-v3w \
  --out data/predictions-dev-4b-lora-v3w.json
python eval/evaluate.py --data data/jev-210-split.jsonl \
  --preds data/predictions-dev-4b-lora-v3w.json --split dev

# blind_test（已解封作废，仅作复算）
python eval/infer_eval.py --split blind_test --adapter ./jev-lora-4b-v3w \
  --out data/predictions-blind-4b-lora-v3w.json
python eval/evaluate.py --data data/jev-210-split.jsonl \
  --preds data/predictions-blind-4b-lora-v3w.json --split blind_test

# 五档评测（五档 exact + 折回三档）
python eval/eval_5tier.py data/jev-210-split.jsonl data/predictions-dev-4b-lora-5t.json dev
```

## 6. 耗时（RTX 5050 8GB）

| 任务 | 时间 |
|---|---|
| train 360 × 3 epoch（135 步） | 12.6 ~ 21 分钟 |
| train 1560 × 3 epoch（585 步） | ~75 分钟 |
| train 1560 × 1 epoch | ~20 分钟 |
| dev 150 条推理 | ~7 分钟 |
| blind 120 条推理 | ~5 分钟 |

## 7. 踩坑（复现必看）

1. **`enable_thinking=False`**：Qwen3 的 chat template 默认开思考模式，`apply_chat_template` 必须传这个参数
   （训练脚本里已处理）；否则输出会跑到 `reasoning_content` 里、格式对不上。
2. **dev 不能当测试集**：150 条被提示词反复调过，report 的 dev 数是有偏的；无偏数看 blind。
3. **blind_test 只解封一次**：已用完 → 作废；以后的新评估要造新数据。
4. **每次训练都是第 1 轮最好**：eval_loss 第 2 轮起上升，早停生效（`load_best_model_at_end`）。
5. **加数据 / 调权重都没突破 72.7%（dev）**：v4 打平、v5 更差；下一条路是造新数据或二阶段/自一致性。
6. **标签口径**：三档映射只用 `eval/mapping.py`；id57 改标后 69.3% → 68.7%。

## 8. 训练到现在的实验路线（时间线）

1. 提示词基线：五档 53.3% → 三档 v1 **68.7%**；v2/v3 提示词实验证明「一般↔差」零和
2. 手机侧：0.6B LoRA 40%、Delphi-447M 33% → 放弃手机训练
3. 换电脑：4B QLoRA v1 68.0% → v2 70.0%
4. **加权训练 v3w 72.7%**（好/差×1.5，一般×0.5）
5. 五档 QLoRA：51.3% exact，折三档 71.3% → 没解决
6. 外部模型生成 1200 条边界数据（对比对 357 组）→ v4 72.7%（打平）、v5 70.7%
7. **blind_test 解封：90.8%**（109/120）→ 达 85% 目标

## 9. 合并 / 上手机（可选）

```bash
python train/merge.py --model Qwen/Qwen3-4B --adapter ./jev-lora-4b-v3w --out ./jev-merged
# 再用 llama.cpp 的 convert_hf_to_gguf.py 转 GGUF，在手机 llama.cpp 上跑
```
（手机端推理要求 `"chat_template_kwargs": {"enable_thinking": false}` + 系统提示词用 `train/SYSTEM_PROMPT.txt`）
