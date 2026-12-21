# 下一步：三档、目标 85%、数据缺口的交接说明

> 写给下一位接手的人/模型。当前最好模型 **4B QLoRA v3w：dev 109/150 = 72.7%**。

## 硬约束（用户明确要求）

- **只用三档**（好 / 一般 / 差），不换五档
- **不换大模型**：部署在手机端 Qwen3-4B，8B 以上不可用
- **好 / 差要越高越好**，整体（三档平均）目标 **85%**
- blind_test 120 条已封存，**只在最终模型上解封一次**，开发期不许碰

## 当前成绩（dev 150，均为 Qwen3-4B QLoRA，取第 1 轮）

| 方案 | 总体 | 好 | 一般 | 差 |
|---|---|---|---|---|
| 提示词基线 v1 | 68.7% (103) | 67% | 38% | 89% |
| QLoRA v1（r16 qkvo lr1e-4） | 68.0% (102) | 73% | 36% | 86% |
| QLoRA v2（r32 全线性 lr5e-5） | 70.0% (105) | 67% | 53% | 82% |
| **QLoRA v3w（加权 好/差×1.5 一般×0.5）** | **72.7% (109)** | 67% | 60% | 84% |
| QLoRA 五档（折回三档） | 71.3% (107) | — | — | — |

目标 85% = 128/150，需**再多对 19 题**：
好 20/30→26，一般 28/47→40，差 61/73→63。

## v3w 的 41 条错误在哪

```
差→一般  11         一般→差  11
一般→好   8         好→一般   8
好→差    2          差→好    1
```

**错误全在相邻档边界**，好↔差 只有 3 条。按错误方向要补的数据：

| 错误方向 | 条数 | 需要补的边界样本 |
|---|---|---|
| 差↔一般 | 22 | 「找借口 vs 真承认+行动计划」「按规矩办事 vs 冷漠旁观」 |
| 一般↔好 | 16 | 「主动超出分内 vs 只做分内事」 |
| 好↔差 | 3 | 不用管 |

两条典型错例：

- `id2`：欠钱定下明确还款日期和金额 → 标「一般」，模型判「好」——**「给出计划」和「主动超出本分」的线没学会**
- `id22`：妈妈失约后道歉并补救，但强调工作无奈 → 标「一般」，模型判「好」

## 为什么判断是缺数据

1. **每次训练第 1 轮最好**（eval_loss 第 2 轮起上升）→ 360 条一个 epoch 就吃透，第 2 轮开始背答案
2. **错误集中在你没见过的边界**（见上）
3. **没有闲置数据**：`jev-train-expansion-300` / `jev-general-60` / `jev-train-good-diverse-20` 已全部在 train 360 内
4. 五档失败也是同样原因：train 里「良好」只有 30 条，模型从不输出「良好」

## 数据现状

- `data/jev-210-split.jsonl`：training 360（三档各 120）/ dev 150 / blind_test 120
- dev 三类分布 30 / 47 / 73（好 / 一般 / 差），1 条好 = 3.3pt，看波动时注意噪声
- 五档原标签在 `grade` 字段：train 为 优秀120 良好30 及格30 一般60 不合格60 恶劣60
- 三档映射唯一来源 `eval/mapping.py`（好=优秀；一般=良好+及格+外部一般；差=不合格+恶劣）

## 建议的下一步（按优先级）

1. **补边界数据**（最缺）
   - 对比对（contrastive pairs）最对症：同场景改一两句让档位翻转
   - LLM 批量生成 + 人工复核（之前用小豆生成过 60 条「一般」边界样本，可复用这套流程）
   - 建议目标量：现有 360 的 **3~5 倍**（约 1000~1500 条）
2. **学习曲线实验（还没跑）**：train 取 1/3（120）、2/3（240）、全量（360）各训一版，
   画「数据量 ↔ dev 准确率」曲线，估算到 85% 还需要多少条（3 次训练约 1 小时）
3. **低成本不换数据的小手段**（可选）
   - 加权比例再调：如 好/差 ×2.0、一般 ×0.5
   - 自一致性投票：同一题采样 3~5 次多数表决（推理慢 3~5 倍，不重训）
4. **标签疑义审计**：v3w 错的 41 条里有多少是标签本身可争议（如 id2/id22）→ 统一口径比造新数据便宜

## 复现命令（本机 RTX 5050 8GB）

```powershell
cd E:\demo\tunaguzhen
python train/train_qlora.py --data data/jev-210-split.jsonl --model D:/models/qwen/Qwen3-4B `
  --epochs 3 --lr 5e-5 --lora-r 32 --lora-targets all `
  --class-weights "好=1.5,差=1.5,一般=0.5" --out E:/demo/tunaguzhen/jev-lora-4b-v3w
python eval/infer_eval.py --split dev --adapter jev-lora-4b-v3w --out data/predictions-dev-4b-lora-v3w.json
python eval/evaluate.py --data data/jev-210-split.jsonl --preds data/predictions-dev-4b-lora-v3w.json --split dev
```

## 环境与坑

- `D:\models\qwen\Qwen3-4B`（7.6 GB）；系统 Python310 + torch 2.14 cu130 + bitsandbytes 0.51.0 + peft 0.19.1
- **训练和推理 `apply_chat_template` 都要 `enable_thinking=False`**（否则 Qwen3 模板生成思考段，标签对不上）
- 训练 13~22 分钟/次，dev 推理约 7 分钟；每次都是 eval_loss 第 1 轮最低（早停生效）
- adapter 253 MB 未入库（GitHub 100 MB 限制），在本地 `jev-lora-4b-v3w/`
- 本机 git clone/push 超时，用 GitHub Contents API 提交（`E:\demo\gh_api_commit.py`）
