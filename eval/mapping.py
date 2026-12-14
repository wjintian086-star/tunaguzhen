"""五档 / 六标签 → 三档 的唯一映射来源。"""
TO3 = {
    "优秀": "好",
    "良好": "一般",
    "及格": "一般",
    "不合格": "差",
    "恶劣": "差",
    "一般": "一般",   # 外部生成的边界样本标签
}
LABELS3 = ["好", "一般", "差"]
LABELS5 = ["优秀", "良好", "及格", "不合格", "恶劣"]


def to3(grade: str) -> str:
    if grade not in TO3:
        raise ValueError(f"未知标签: {grade!r}")
    return TO3[grade]


def to3_from_row(row: dict) -> str:
    """优先用落盘的 grade3，其次从 grade 映射。"""
    g = row.get("grade3")
    if g is not None:
        if g not in LABELS3:
            raise ValueError(f"grade3 非法: {g!r} (id={row.get('id')})")
        return g
    return to3(row["grade"])
