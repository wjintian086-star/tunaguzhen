# -*- coding: utf-8 -*-
"""五档预测评测：五档 exact 准确率 + 折回三档的准确率"""
import json
import sys
import collections
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapping import to3

data_path = sys.argv[1] if len(sys.argv) > 1 else "data/jev-210-split.jsonl"
pred_path = sys.argv[2] if len(sys.argv) > 2 else "data/predictions-dev-4b-lora-5t.json"
split = sys.argv[3] if len(sys.argv) > 3 else "dev"

rows = [json.loads(l) for l in open(data_path, encoding="utf-8") if l.strip()]
rows = {r["id"]: r for r in rows if r.get("split") == split}
preds = {p["id"]: p.get("pred") for p in json.load(open(pred_path, encoding="utf-8"))}
ids = [i for i in preds if i in rows]

five = ["优秀", "良好", "及格", "不合格", "恶劣"]
ok5 = sum(1 for i in ids if preds[i] == rows[i]["grade"])
ok3 = 0
unk = 0
for i in ids:
    p = preds[i]
    if p is None:
        unk += 1
        continue
    p3 = to3(p) if p in five else p
    if p3 == rows[i]["grade3"]:
        ok3 += 1
n = len(ids) - unk
print("n=%d unk=%d" % (n, unk))
print("五档 exact: %d/%d = %.1f%%" % (ok5, n, 100 * ok5 / n))
print("折回三档:   %d/%d = %.1f%%" % (ok3, n, 100 * ok3 / n))
c = collections.Counter((rows[i]["grade"], preds[i]) for i in ids if preds[i] in five)
print("五档混淆（行真值）:")
print("      " + " ".join("%6s" % g for g in five))
for t in five:
    print("%6s " % t + " ".join("%6d" % c.get((t, p), 0) for p in five))
