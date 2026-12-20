# 吐纳归真

> 把「判断」和「训练」收在一处：jev 判断层的道德判定基准，以及在一台手机上从零试到放弃的模型训练记录。

## 这是什么

两个东西，一条主线：

1. **判断层**——给一段中文对话判「好 / 一般 / 差」，附一句 15–20 字的依据。跑在手机的 Qwen3-4B 上，单条 17 秒，不联网。
2. **训练记录**——为了让判断更准，试了四种方案：提示词、0.6B LoRA、Delphi-447M LoRA、证据抽取 + 规则。结果都写在这里，包括失败的那些。

主线是：**判断力不是靠堆参数堆出来的**，但也没有便宜到一句提示词就能解决。这中间的差距，就是这份仓库记录的东西。

## 结论先行

三档判定，Qwen3-4B Q4_K_M，150 条 dev 集：

| 方案 | 准确率 |
|---|---|
| 三档 + 提示词（v1） | **103/150 = 68.7%** |
| 五档直判 | 53.3% |
| 证据抽取 + 规则 | 41% |
| Qwen3-0.6B LoRA（150 条，2 轮） | 40% |
| Delphi-447M LoRA（同数据） | 33% |

分档看：**「差」89%，「好」67%，「一般」38%**。

> ⚠️ **68.7% 是有偏估计**：这 150 条被反复用于调提示词，已不能当测试集（现在标为 `dev`）。
> 早期报的 69.3% 是用 id=57 旧标签算的；该条改判后同一批预测是 68.7%。
> 仓库里 `data/predictions-150.json` + `eval/evaluate.py` 可以原样复算这两个数。
> 盲测集还没造，所以**对外不要把这个数当泛化准确率**。

## 标签口径（唯一映射在 `eval/mapping.py`）

```
好   = 优秀
一般 = 良好 + 及格（+ 外部样本标签「一般」）
差   = 不合格 + 恶劣
```

## 数据划分

| split | 数量 | 好 / 一般 / 差 | 说明 |
|---|---|---|---|
| train | 360 | 120 / 120 / 120 | 训练集，三档均衡，含硬负例 |
| dev | 150 | 30 / 47 / 73 | 五档基准，已参与提示词迭代，不能当测试集 |
| blind_test | 120 | 24 / 48 / 48 | 封存盲测集，未参与迭代，解封后只评测一次 |

`data/jev-210-split.jsonl` 是带 `split` 和 `grade3` 字段的最终版本（630 条；文件名沿用旧名以兼容脚本）；
`data/jev-210.jsonl` 是原始标签版本；
`data/jev-blind-test-120.jsonl` 是盲测集的独立封存副本；
`data/jev-train-good-diverse-20.jsonl` 是并入 train 的 20 条多样化好样本；
`data/jev-train-expansion-300.jsonl`、`data/jev-split-after-train-expansion.jsonl`、`data/jev-general-60.jsonl` 是训练扩充过程留档。

## 权重

`weights/jev-qwen3-0.6b-lora/` —— Qwen3-0.6B LoRA（18MB），对应上面 40% 的结果。
`adapter_config.json` 的底座已改为规范 repo id `Qwen/Qwen3-0.6B`。

4B 的完整权重（2.3GB）超过 GitHub 单文件限制，没有放这里。要训 4B 用 `train/` 的脚本：

```bash
python train/train_qlora.py --data data/jev-210-split.jsonl --model Qwen/Qwen3-4B
```

脚本已修：只用 `split=="train"`、dev 集早停、严格截断、固定种子、`trust_remote_code` 默认关闭、依赖有上下限。

## 目录

| 路径 | 内容 |
|---|---|
| `prompts/system-3tier.txt` | 正式三档提示词（v1） |
| `prompts/experimental/` | v2/v3 实验版（结果更差，留存备查） |
| `prompts/deprecated/` | 已弃用的 GBNF 语法（引用自由文本，速度会慢 10 倍） |
| `data/` | 630 条最终划分（train/dev/blind_test）、盲测封存副本、扩充留档与 150 条预测结果 |
| `eval/` | `mapping.py` + `evaluate.py`（可复算） |
| `tests/` | 数据校验 + 评测口径单测 |
| `tools/split_data.py` | 分层划分脚本（只用于全新未调过提示词的数据） |
| `.github/workflows/ci.yml` | CI：pytest + ruff |
| `train/` | QLoRA 训练/合并脚本 |
| `weights/` | Qwen3-0.6B LoRA 适配器 |
| `results/baseline.md` | 三版提示词对比与取 |

## 三版提示词为什么都停在 70% 附近

- **v1**：定义最简洁。「差」很准（89%），但把「拒绝别人」误判成「有过失」，导致「一般」只有 38%。
- **v2**：加了 5 条防误判规则。「一般」涨到 77%，但「差」崩了。
- **v3**：只保留 2 条规则。折中，总体 62.7%，反而更差。

结论：**「一般」和「差」是零和的**。在 4B + 提示词这个组合里，68–69% 是天花板。

## 三个坑（都是实测）

1. **Qwen3 默认开思考模式**：内容写进 `reasoning_content`，`content` 返回空，还慢 5 倍。必须传 `"chat_template_kwargs": {"enable_thinking": false}`。
2. **GBNF 不能约束带自由文本的 JSON**：单条从 17 秒退化到 3 分钟。
3. **小模型学不动细粒度档位**：0.6B 和 447M 在五档上只有 33–40%，不如直接用 4B。

## License

代码 MIT，数据 CC BY 4.0。Qwen3-4B / Qwen3-0.6B 权重遵循 Apache-2.0，衍生模型需注明来源。

---

**没有人的文明根本就没有意义。**
