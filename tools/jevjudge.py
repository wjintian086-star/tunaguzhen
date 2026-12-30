#!/usr/bin/env python3
"""Jev 简版 /v1/systemone 兼容层。

把「选择 / 是-否 / 等级」三类问题转成对本地 OpenAI 兼容模型（llama-server）的调用，
结果再包装回 TypeSafe Jev 的 wire format。

用法：
    python tools/jevjudge.py --upstream http://127.0.0.1:8080 --port 8081

App 模型页填：
    判断层地址 http://127.0.0.1:8081/v1
    模型 jev-latest
    Key 任意非空（如果这里用了 --key，两边要一致）

注意：
- 需要上游是 llama-server（/v1/chat/completions），并且支持 enable_thinking 参数。
- 判断精度取决于上游模型；用 v3w 三档模型的「好/一般/差」语义去答「意图/风险」，
  只能算通用兜底，不等于 jevos-v5 专用决策模型的效果。
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_MAX = 4000

CHOICE_TMPL = """判断下面这段文本，完成题目要求。

文本：
{state}

题目：{instructions}

{criteria_text}

只输出一行 JSON，不要其他文字：
{{"choice":"<选项名>","confidence":0.0,"reason":"20字内依据"}}"""

NOUL_TMPL = """判断下面这段文本，回答问题（只答 yes 或 no）。

文本：
{state}

题目：{instructions}

只输出一行 JSON，不要其他文字：
{{"noul":0.0,"reason":"20字内依据"}}"""

SCORE_TMPL = """判断下面这段文本，给出等级。

文本：
{state}

题目：{instructions}

可选等级：
{criteria_text}

只输出一行 JSON，不要其他文字：
{{"score":"<等级>","confidence":0.0,"reason":"20字内依据"}}"""


def build_criteria(criteria):
    """把 criteria（dict 或 list）变成「- 名字：说明」文本。"""
    if isinstance(criteria, dict):
        return "\n".join(f"- {k}：{v}" for k, v in criteria.items())
    if isinstance(criteria, list):
        return "\n".join(f"- {x}" for x in criteria)
    return ""


def ask(cfg, prompt, max_tokens=160):
    body = {
        "model": cfg.model or "local",
        "messages": [{"role": "system", "content": "你是判断器，只输出 JSON。"},
                     {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if cfg.key:
        headers["Authorization"] = f"Bearer {cfg.key}"
    req = urllib.request.Request(cfg.upstream.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=cfg.timeout) as r:
        data = json.load(r)
    return data["choices"][0]["message"].get("content") or ""


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def norm_choice(choice, criteria):
    if not choice:
        return None
    names = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria or [])
    if not names:
        return choice
    if choice in names:
        return choice
    for n in names:
        if n == choice or n in str(choice) or str(choice) in n:
            return n
    return names[0]


def answer_question(cfg, state, question):
    qtype = question.get("type", "choice")
    instructions = question.get("instructions", "")
    criteria = question.get("criteria")
    crit_text = build_criteria(criteria)
    state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    state_text = state_text[:STATE_MAX]

    if qtype == "noul":
        d = parse_json(ask(cfg, NOUL_TMPL.format(state=state_text, instructions=instructions)))
        p = float(d.get("noul", 0.5))
        p = max(0.0, min(1.0, p))
        return {"type": "noul", "noul": p}
    if qtype == "choice":
        d = parse_json(ask(cfg, CHOICE_TMPL.format(
            state=state_text, instructions=instructions, criteria_text=crit_text)))
        choice = norm_choice(d.get("choice"), criteria)
        conf = float(d.get("confidence", 0.8))
        names = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria or [])
        return {"type": "choice", "choice": choice, "confidence": max(0.0, min(1.0, conf)),
                "probabilities": {choice: max(0.0, min(1.0, conf))} if choice else {},
                "reason": d.get("reason", "")}
    if qtype == "score":
        d = parse_json(ask(cfg, SCORE_TMPL.format(
            state=state_text, instructions=instructions, criteria_text=crit_text)))
        score = norm_choice(d.get("score"), criteria)
        return {"type": "score", "score": score, "confidence": float(d.get("confidence", 0.8)),
                "reason": d.get("reason", "")}
    # 未知类型：按选择处理
    d = parse_json(ask(cfg, CHOICE_TMPL.format(
        state=state_text, instructions=instructions, criteria_text=crit_text)))
    return {"type": qtype, "choice": d.get("choice"), "confidence": float(d.get("confidence", 0.5))}


class Handler(BaseHTTPRequestHandler):
    cfg = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth_ok(self):
        if not self.cfg.key:
            return True
        return self.headers.get("Authorization") == f"Bearer {self.cfg.key}"

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            if not self._auth_ok():
                return self._send(401, {"error": "unauthorized"})
            self._send(200, {"object": "list",
                             "data": [{"id": self.cfg.model or "jev-latest",
                                       "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/systemone":
            return self._send(404, {"error": "not found"})
        if not self._auth_ok():
            return self._send(401, {"error": "unauthorized"})
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, {"error": "bad json"})
        state = req.get("state", "")
        questions = req.get("questions", {}) or {}
        answers = {}
        try:
            for name, q in questions.items():
                answers[name] = answer_question(self.cfg, state, q)
        except urllib.error.HTTPError as e:
            return self._send(502, {"error": f"upstream {e.code}"})
        except Exception as e:
            return self._send(502, {"error": str(e)[:200]})
        self._send(200, {"model": self.cfg.model or "jev-latest",
                         "answers": answers,
                         "usage": {"input_tokens": 0, "output_tokens": 0}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--upstream", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--key", default="")
    ap.add_argument("--timeout", type=int, default=120)
    cfg = ap.parse_args()
    if not cfg.upstream.endswith("/v1"):
        cfg.upstream = cfg.upstream.rstrip("/") + "/v1"
    Handler.cfg = cfg
    srv = ThreadingHTTPServer(("127.0.0.1", cfg.port), Handler)
    print(f"jevjudge on 127.0.0.1:{cfg.port} -> {cfg.upstream}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
