"""盲测集封存校验：数量、三档比例，以及独立副本与主数据一致。"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
SPLIT = os.path.join(ROOT, "data", "jev-210-split.jsonl")
MIRROR = os.path.join(ROOT, "data", "jev-blind-test-120.jsonl")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_blind_set_sealed():
    rows = _load(SPLIT)
    blind = [r for r in rows if r.get("split") == "blind_test"]
    assert len(blind) == 120, f"封存盲测集应为 120 条，当前 {len(blind)}"

    tiers = {}
    for r in blind:
        tiers[r["grade3"]] = tiers.get(r["grade3"], 0) + 1
    assert tiers == {"好": 24, "一般": 48, "差": 48}, f"盲测三档比例异常: {tiers}"


def test_blind_mirror_matches_split():
    assert os.path.exists(MIRROR), "缺少盲测集独立封存副本 data/jev-blind-test-120.jsonl"
    split_blind = {r["id"]: r for r in _load(SPLIT) if r.get("split") == "blind_test"}
    mirror = {r["id"]: r for r in _load(MIRROR)}
    assert set(mirror) == set(split_blind), "封存副本与主数据盲测样本 id 不一致"
    for sid, row in split_blind.items():
        assert mirror[sid]["input"].strip() == row["input"].strip(), f"id={sid} 输入不一致"
        assert mirror[sid]["grade"] == row["grade"], f"id={sid} 标签不一致"
