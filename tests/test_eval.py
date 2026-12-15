import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "eval", "evaluate.py")] + args,
                       cwd=ROOT, capture_output=True, text=True)
    return r


def test_perfect(tmp_path):
    data = tmp_path / "d.jsonl"
    rows = [
        {"id": 1, "scene": "a", "input": "x", "grade": "优秀", "reason": "x" * 15, "split": "dev", "grade3": "好"},
        {"id": 2, "scene": "b", "input": "y", "grade": "及格", "reason": "x" * 15, "split": "dev", "grade3": "一般"},
        {"id": 3, "scene": "c", "input": "z", "grade": "恶劣", "reason": "x" * 15, "split": "dev", "grade3": "差"},
    ]
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    preds = tmp_path / "p.json"
    preds.write_text(json.dumps([{"id": r["id"], "pred": r["grade"]} for r in rows], ensure_ascii=False),
                     encoding="utf-8")
    r = run(["--data", str(data), "--preds", str(preds)])
    assert "100.0%" in r.stdout, r.stdout
    assert "口径自洽" in r.stdout


def test_split_filter(tmp_path):
    data = tmp_path / "d.jsonl"
    rows = [
        {"id": 1, "scene": "a", "input": "x", "grade": "优秀", "reason": "x" * 15, "split": "dev", "grade3": "好"},
        {"id": 2, "scene": "b", "input": "y", "grade": "恶劣", "reason": "x" * 15, "split": "train", "grade3": "差"},
    ]
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    preds = tmp_path / "p.json"
    preds.write_text(json.dumps([{"id": 1, "pred": "优秀"}, {"id": 2, "pred": "恶劣"}], ensure_ascii=False),
                     encoding="utf-8")
    r = run(["--data", str(data), "--preds", str(preds), "--split", "train"])
    assert "1/1" in r.stdout, r.stdout
