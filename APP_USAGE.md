# 手机 App 使用说明（Jev 简版 + 本地模型）

> 对应开源项目：**jev-simple-apk**（Android 输入法，仅判断模式）
> 完整施工手册见：**jev-local-skill** 仓库的 `SKILL.md`

## 先说清楚：两个模型、两种接口

| 层 | 模型 | 输出 | 端口 |
|---|---|---|---|
| 判断层 | jevos-v5（591MB） | 8 类意图 + 0-9 风险 | 8082 → 8081 兼容层 |
| 生成层 | Qwen3-4B | 文本候选 | 8080 |
| **本仓库 v3w 三档模型** | Qwen3-4B + LoRA | `{"grade":"好\|一般\|差","reason":"..."}` | 8080（OpenAI 兼容） |

⚠️ **本仓库训练的三档模型输出的是「好/一般/差 + 理由」，不是 App 判断层要的「8 类意图 + 0-9 风险」格式。**
所以它**不能直接替换 8081 判断层**——要接进去需要写一层兼容脚本，把三档结果转成 App 的协议（可参考 `jev-local-skill` 里的 `jevjudge.py` 模式）。

## 一、安装 App

下载地址（Releases）：
https://github.com/wjintian086-star/jev-simple-apk/releases/download/v0.2/jev-simple-judgeonly.apk

- 这是 **仅判断模式** 构建：只输出意图 / 风险 / 建议，不生成候选
- 签名与上游版本不同，**安装前先卸载旧版**（否则提示“应用未安装”）
- 要求 arm64，Android 8+（minSdk 26 / targetSdk 35）

## 二、App 里的配置

打开 App → 模型页：

| 项 | 填什么 |
|---|---|
| 判断层地址 | `http://127.0.0.1:8081/v1` |
| 判断层模型 | `jev-latest` |
| 判断层 Key | 任意非空（留空会被 App 换成内置云端，必须填） |
| 生成层地址 | 留空 = 仅判断模式（或用 8080 接 Qwen3-4B） |

⚠️ 三个坑（实测）：

- **Key 不能留空**：App 检测到空 Key 会静默走云端的 `101.132.131.220`，你填的本地地址直接失效
- **不要用 `/health` 判断链路通没通**：`/health` 不校验 API Key，会“假通过”；必须用 `/v1/models` 或真实业务请求 `/v1/systemone` 验证
- **生成层不要填 8081**（8081 是判断层兼容层）

## 三、启动三进程本地服务

按 `jev-local-skill` 的说明（Termux + llama.cpp）：

```bash
# 8080 生成层
llama-server -m qwen3-4b-q4_k_m.gguf -c 2048 -t 6 --host 127.0.0.1 --port 8080

# 8082 判断层后端（jevos-v5）
llama-server -m jevos-v5-q4_k_m.gguf -c 1024 -t 6 --host 127.0.0.1 --port 8082

# 8081 协议兼容层（把 /v1/systemone 转给 8082）
python jevjudge.py
```

启动后用真实请求验证：

```bash
curl http://127.0.0.1:8081/v1/models
curl -X POST http://127.0.0.1:8081/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"input":"你欠我的钱什么时候还？"}'
```

## 四、使用本仓库的 v3w 三档模型

模型适配器在 `weights/jev-qwen3-4b-lora-v3w/`（12 个分片，需拼回一个文件）：

```bash
cat adapter_model.safetensors.part* > adapter_model.safetensors
```

然后二选一：

**A. 合并成 HF 权重再转 GGUF**

```bash
python train/merge.py --model Qwen/Qwen3-4B --adapter ./adapter_model.safetensors --out ./jev-merged
python llama.cpp/convert_hf_to_gguf.py ./jev-merged --outfile jev-4b-v3w-f16.gguf
llama-quantize jev-4b-v3w-f16.gguf jev-4b-v3w-q4_k_m.gguf Q4_K_M
```

**B. 用 llama.cpp 的 LoRA 加载（不合并）**

把 LoRA 转成 GGUF 格式后：

```bash
llama-server -m qwen3-4b-q4_k_m.gguf \
  --lora jev-4b-v3w-lora.gguf \
  -c 2048 -t 6 --host 127.0.0.1 --port 8080
```

**调用时要带系统提示词**（`prompts/system-3tier.txt`），并且**必须关闭 thinking**：

```json
{
  "messages": [
    {"role":"system","content":"<prompts/system-3tier.txt 的内容>"},
    {"role":"user","content":"<对话文本>"}
  ],
  "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

不关 thinking 会返回空 `content`（内容在 `reasoning_content` 里），还慢 5 倍。

## 五、三种用法怎么选

| 想干什么 | 用哪个 |
|---|---|
| 输入法里判断对方消息的意图/风险 | Jev 简版 + jevos-v5 判断层 + 三进程服务 |
| 给一段对话判道德水准（好/一般/差） | v3w 三档模型（llama-server 8080 + 系统提示词） |
| 任何 OpenAI 兼容客户端 | 直接把 8080 当 OpenAI 接口用 |

## 六、实测数据

- v3w 4B LoRA：dev 72.7%（好 67% / 一般 60% / 差 84%），盲测 90.8%（已作废）
- 单条推理：约 17 秒（Qwen3-4B Q4_K_M，手机 CPU）
- 注意：**30 秒内**可以满足，但开 thinking 会超时

## 七、兼容层 jevjudge.py 怎么用

仓库里已经带了兼容层（单文件、只用 Python 标准库）：

```bash
python tools/jevjudge.py --upstream http://127.0.0.1:8080 --port 8081
```

需要鉴权时加 `--key sk-xxx`（App 判断层的 Key 也填同一个）。启动后：

```bash
curl http://127.0.0.1:8081/v1/models
curl -X POST http://127.0.0.1:8081/v1/systemone -H 'Content-Type: application/json' -d '{
  "model":"jev-latest","state":"这个需求你今天跟一下",
  "questions":{"intent":{"type":"choice","instructions":"对方真实意图是什么？",
    "criteria":{"派活":"对方要我做一件事","问进度":"对方在问进展","闲聊":"聊天"}}}}'
```

支持的题型：`choice`（选择）、`noul`（是/否，返回 0~1）、`score`（等级）。

注意：兼容层把问题转给通用 LLM 回答，**精度取决于上游模型**。
意图/风险判断仍推荐专用决策模型 jevos-v5；v3w 适合「好/一般/差」三档道德判定。
