"""提醒：盲测集尚未建立之前，不要在 README 里把 dev 数字当泛化准确率。"""
import json
import os


def test_blind_set_status():
    p = os.path.join(os.path.dirname(__file__), "..", "data", "jev-210-split.jsonl")
    rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    blind = [r for r in rows if r.get("split") == "blind_test"]
    assert len(blind) == 0, "已有盲测集，请更新 README 的警示段落"
