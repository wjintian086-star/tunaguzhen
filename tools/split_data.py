#!/usr/bin/env python3
"""按标签分层划分 train / dev / blind_test（默认 60/20/20），固定种子可复现。

⚠️ 只应对**全新采集、从未用于调提示词**的数据使用。
现有 210 条（150 基准已参与提示词迭代）不要再跑这个脚本造盲测集，
否则 blind_test 里躲着调过的题，报出来的"盲测"是假的。

示例：
    python tools/split_data.py --in new-data.jsonl --out data/new-split.jsonl --seed 42
"""
import argparse
import collections
import json
import random

from eval.mapping import to3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--by", choices=["grade", "grade3"], default="grade3",
                    help="分层依据，默认三档")
    a = ap.parse_args()

    with open(a.inp, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(a.seed)
    buckets = collections.defaultdict(list)
    for r in rows:
        g = r.get("grade3") or (to3(r["grade"]) if a.by == "grade3" else r["grade"])
        buckets[g].append(r)

    result = []
    for grade, group in sorted(buckets.items()):
        group = group[:]
        rng.shuffle(group)
        n = len(group)
        n_dev = max(1, round(n * 0.20))
        n_blind = max(1, round(n * 0.20))
        for i, r in enumerate(group):
            r = dict(r)
            if i < n_dev:
                r["split"] = "dev"
            elif i < n_dev + n_blind:
                r["split"] = "blind_test"
            else:
                r["split"] = "train"
            result.append(r)

    result.sort(key=lambda r: r["id"])
    with open(a.out, "w", encoding="utf-8") as f:
        for r in result:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = collections.Counter(r["split"] for r in result)
    print(f"写出 {len(result)} 条 -> {a.out}")
    print("划分统计:", dict(counts))
    for grade in sorted(buckets):
        part = collections.Counter(r["split"] for r in result if r.get("grade3") == grade)
        print(f"  {grade}: {dict(part)}")


if __name__ == "__main__":
    main()
