# 手机端训练实录（Qwen3-0.6B / LoRA）

> 全程在一台 Android 手机上完成：无 root、无 GPU、proot Ubuntu、8 核 ARM、15GB RAM。
> 结论先说：**流程能跑通，效果不行**。这份文档记录了能跑通的每一步、耗时和踩过的坑。

## 结论

| 尝试 | 数据 | 时间 | 结果 |
|---|---|---|---|
| 0.6B LoRA 五档（q/k/v/o r16） | 135 训 / 15 评 | 约 2 小时 | 40%，loss 3.9 |
| Delphi-447M LoRA（道德判断底座） | 135 / 15 | 约 2 小时 | 33%，输出退化 |
| 0.6B LoRA 三档 | train 360 | 约 2 小时 | loss 2.74→0.64，但评测时格式崩，不可用 |

手机训练只适合**验证流程**，不适合真正提升准确率。4B 在手机上训练会 OOM。

## 环境

- 设备：15GB RAM、8 核、无 GPU
- 环境：DSH 里的 Ubuntu 24.04（proot）
- Python 3.12、torch 2.15 CPU、transformers 5.23、peft 0.21.3
- 模型：Qwen3-0.6B（safetensors 1.5GB）、Delphi-447M（894MB）

## 一、装依赖

```bash
# 用 CPU 版 torch，别从清华源直接装（会拖 3GB 的 nvidia 包）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers peft datasets accelerate
```

实测：CPU wheel 约 170MB，20 秒下完；如果直接 `pip install torch` 会拉
`nvidia-cudnn-cu13`（595MB）等一堆 CUDA 库，手机上纯属浪费。

## 二、下载模型

Qwen3-0.6B 通过 hf-mirror 下载。要点：

- `Content-Length` 可能返回 0（chunked），不能靠它校验
- 大文件会断，断点续传先测 `Range` 是否返回 206
- 下完用 safetensors 头校验：读前 8 字节（头长度）+ JSON 头，
  用 `data_offsets` 最大值核对文件大小，能确认没截断

## 三、训练脚本

脚本在 `train/train_phone_0630.py`，核心配置：

| 项 | 值 |
|---|---|
| 基座 | Qwen3-0.6B，**fp32**（bf16 在这台机器上反而慢 1.7 倍） |
| LoRA | r=16，target=q/k/v/o，alpha=32 |
| 数据 | `jev-210-split.jsonl` 的 `split=="train"`（360 条），三档平衡 120/120/120 |
| 序列 | maxlen=160（先截答案再截 prompt） |
| 批次 | batch=2，梯度累积 8 |
| lr | 2e-4，2 epoch |
| 种子 | 固定 42 |

运行：

```bash
python3 -u train/train_phone_0630.py > train_phone.log 2>&1
```

**必须用受管后台任务跑**。用 `nohup ... &` 的话，父 shell 退出后进程会被系统清掉
（我们踩过：日志停在“加载完权重”第一步都没跑）。

## 四、实测耗时

| 项 | 实测 |
|---|---|
| 加载 0.6B 模型 | 3 秒 |
| 单步（batch 2，maxlen 160，fp32） | 23–39 秒 |
| 一个 epoch（180 步） | 约 50–60 分钟 |
| 2 个 epoch | 约 2 小时 |
| 可用内存 | 训练时约 4.5GB（总 15GB） |
| PyTorch CPU 有效算力 | ≈10 GFLOPS |

**注意**：

- 同时跑两个训练进程会把时间翻倍（有一回忘了杀旧的，两个进程各吃 4 核）
- 训练一跑，Android 的 swap 从 0 涨到 9GB，推理从 12 秒/条退化到 60–80 秒/条
- 训练完重启手机能恢复
- 内存不够时系统会直接杀进程（不是报 OOM），必须看日志确认

## 五、评测时的致命坑

训练 loss 降得很漂亮（2.74 → 0.64，最后到 0.02），一评测就露馅：

1. 提示词里写 `{"grade":"好|一般|差","reason":"..."}`
   → 小模型原样输出 `"grade":"好|一般..."`
2. 提示词给具体示例 `{"grade":"好","reason":"主动归还多找的零钱"}`
   → 它把示例理由抄下来，每条都一样
3. 换成中性格式
   → 输出乱码 `"grade":"档未推租..."`

**结论**：0.6B 连输出格式都守不住，更别说判断了。
训练 loss 低 ≠ 泛化好，dev 评测才是真的。

## 六、完整操作流程

1. 确认可用内存 ≥5GB（先重启，清 swap）
2. 装 CPU 版 torch + transformers/peft
3. 下载基座模型并校验
4. 准备数据（只取 `split=="train"`，三档映射 `grade3`）
5. 跑训练（受管后台任务，约 2 小时）
6. 训练完先重启手机
7. 用 dev 集评测；**blind 集不要碰**
8. 根据 dev 结果决定要不要上电脑训 4B

## 七、结论

- **能跑**：手机 + proot + 8 核 CPU 能完成 0.6B LoRA 训练
- **不能打**：0.6B 达不到可用准确率，且格式不稳定
- **4B 别想**：可用内存 5GB，4B bf16 权重就 8GB，必 OOM
- **正确路线**：手机只做验证/评测，真正训练去电脑（RTX 5050 8GB，4B QLoRA 1–2 小时）
