#!/usr/bin/env python3
"""可复算评测：数据（真值）+ 预测结果 → 分档/总体准确率 + 混淆矩阵。

用法：
  python eval/evaluate.py --data data/jev-210-split.jsonl --preds data/predictions-150.json
  python eval/evaluate.py --data ... --preds ... --split dev --scheme 3
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapping import LABELS3, to3, to3_from_row  # noqa: E402


def load_data(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    idx = {}
    for r in rows:
        if r["id"] in idx:
            raise ValueError(f"数据里 id 重复: {r['id']}")
        idx[r["id"]] = r
    return idx


def load_preds(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, list):
        return {r["id"]: r.get("pred") for r in raw}
    if isinstance(raw, dict):
        return {int(k): v.get("pred") if isinstance(v, dict) else v for k, v in raw.items()}
    raise ValueError("预测文件格式不支持")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/jev-210-split.jsonl")
    ap.add_argument("--preds", default="data/predictions-150.json")
    ap.add_argument("--split", default="", help="只评某个 split：dev/train/blind_test")
    ap.add_argument("--scheme", choices=["3", "5"], default="3")
    a = ap.parse_args()

    data = load_data(a.data)
    preds = load_preds(a.preds)

    ids = [i for i in preds if i in data]
    missing = sorted(set(preds) - set(data))
    if missing:
        raise SystemExit(f"预测结果里有数据中不存在的 id: {missing[:10]}")
    if a.split:
        ids = [i for i in ids if data[i].get("split") == a.split]

    ok, conf, unknown = 0, Counter(), 0
    labels = LABELS3 if a.scheme == "3" else ["优秀", "良好", "及格", "不合格", "恶劣"]

    def norm(g):
        if a.scheme == "3":
            return to3(g) if g not in LABELS3 else g
        return g

    for i in ids:
        truth = norm(to3_from_row(data[i])) if a.scheme == "3" else data[i]["grade"]
        p = preds[i]
        if p is None:
            unknown += 1
            continue
        pred = norm(p)
        if pred not in labels:
            unknown += 1
            continue
        conf[(truth, pred)] += 1
        ok += truth == pred

    n = len(ids) - unknown
    print(f"样本 {n}（解析失败 {unknown}）")
    print(f"总体准确率 {ok}/{n} = {ok/n:.1%}" if n else "无有效样本")
    for g in labels:
        tot = sum(v for (t, _), v in conf.items() if t == g)
        if tot:
            print(f"  {g}: {conf.get((g, g), 0)}/{tot} = {conf.get((g, g), 0)/tot:.0%}")
    # 口径自洽断言：分档正确数之和 == 总体正确数
    per_sum = sum(conf.get((g, g), 0) for g in labels)
    assert per_sum == ok, f"口径不自洽: 分档合计 {per_sum} != 总体 {ok}"
    print("口径自洽：分档合计 == 总体")
    print("混淆矩阵（行=真值，列=预测）：")
    print("      " + " ".join(f"{g:>4}" for g in labels))
    for t in labels:
        print(f"{t:>4}  " + " ".join(f"{conf.get((t, p), 0):>4}" for p in labels))


if __name__ == "__main__":
    main()
