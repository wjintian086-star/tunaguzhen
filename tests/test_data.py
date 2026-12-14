import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from mapping import LABELS3, to3  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "jev-210-split.jsonl")
ALLOWED = {"优秀", "良好", "及格", "不合格", "恶劣", "一般"}


def rows():
    return [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]


def test_fields():
    for r in rows():
        for k in ("id", "scene", "input", "grade", "reason", "split", "grade3"):
            assert k in r, f"缺字段 {k}: {r.get('id')}"


def test_grade_values():
    for r in rows():
        assert r["grade"] in ALLOWED, r["id"]
        assert to3(r["grade"]) == r["grade3"], r["id"]


def test_reason_length():
    for r in rows():
        n = len(r["reason"])
        assert 15 <= n <= 20, f"id={r['id']} reason 长度 {n}"


def test_ids_unique():
    ids = [r["id"] for r in rows()]
    assert len(ids) == len(set(ids))


def test_input_unique():
    inputs = [r["input"] for r in rows()]
    assert len(inputs) == len(set(inputs))


def test_split_disjoint():
    splits = {}
    for r in rows():
        splits.setdefault(r["split"], set()).add(r["id"])
    assert set(splits) <= {"train", "dev", "blind_test"}
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (splits[names[i]] & splits[names[j]]), "split 重叠"


def test_grade3_valid():
    for r in rows():
        assert r["grade3"] in LABELS3, r["id"]
