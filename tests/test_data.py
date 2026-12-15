"""数据校验单测：守护标签体系、字段、划分与去重。"""
import json
import os

import pytest

DATA = os.environ.get(
    "JEV_DATA",
    os.path.join(os.path.dirname(__file__), "..", "data", "jev-210-split.jsonl"),
)
LABELS = {"优秀", "良好", "及格", "不合格", "恶劣", "一般"}
REQUIRED = {"id", "scene", "input", "grade", "reason", "split", "grade3"}


@pytest.fixture(scope="module")
def rows():
    with open(DATA, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_required_fields(rows):
    for r in rows:
        assert REQUIRED <= set(r), f"id={r.get('id')} 缺字段 {REQUIRED - set(r)}"


def test_grade_in_vocabulary(rows):
    bad = [(r["id"], r["grade"]) for r in rows if r["grade"] not in LABELS]
    assert not bad, f"出现未定义标签: {bad[:5]}"


def test_reason_length(rows):
    bad = [(r["id"], len(r["reason"])) for r in rows
           if not (15 <= len(r["reason"]) <= 20)]
    assert not bad, f"reason 长度越界: {bad[:5]}"


def test_unique_ids(rows):
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "id 重复"


def test_unique_inputs(rows):
    texts = [r["input"].strip() for r in rows]
    assert len(texts) == len(set(texts)), "存在重复样本"


def test_split_coverage(rows):
    splits = {r.get("split") for r in rows}
    assert None not in splits, "数据尚缺 split 字段"
    assert splits <= {"train", "dev", "blind_test"}, f"非法 split: {splits}"


def test_no_test_train_overlap(rows):
    by_split = {}
    for r in rows:
        by_split.setdefault(r.get("split"), set()).add(r["input"].strip())
    train = by_split.get("train", set())
    for name in ("dev", "blind_test"):
        overlap = train & by_split.get(name, set())
        assert not overlap, f"train 与 {name} 存在 {len(overlap)} 条重叠样本"


def test_no_dev_blind_overlap(rows):
    by_split = {}
    for r in rows:
        by_split.setdefault(r.get("split"), set()).add(r["input"].strip())
    overlap = by_split.get("dev", set()) & by_split.get("blind_test", set())
    assert not overlap, f"dev 与 blind_test 重叠 {len(overlap)} 条"


def test_blind_test_ratio(rows):
    """若已有盲测集，比例应在 15%–25%。当前盲测集为 0，跳过。"""
    n = len(rows)
    blind = sum(1 for r in rows if r.get("split") == "blind_test")
    if blind == 0:
        pytest.skip("盲测集尚未建立（需要新造封存）")
    assert 0.15 <= blind / n <= 0.25, f"盲测集比例异常: {blind}/{n}"
