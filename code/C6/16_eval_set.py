"""第六章第一节示例：统一评测集——把前面各节用过的 41 个问题合到一起，每题标上题型、依据条文、参考答案和关键点。

本文件定义读取评测集的函数，供本节其他脚本复用。直接运行时，统计各题型的题数，并检查标注：
依据条文都在语料里；每个关键点至少有一种写法能在依据条文里找到（统一写法后比较）。
运行（在项目根目录）：uv run python code/C6/16_eval_set.py
"""

import json
import sys
import unicodedata
from collections import Counter
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "C5"))  # 复用第五章的检索和生成代码
gen = import_module("14_generate")
metrics = import_module("16_metrics")
TYPES = ["口语", "原文措辞或条号", "多条综合", "指明法规", "无依据", "依据不足"]


def load_eval_set():
    return json.loads((ROOT / "data" / "C6" / "eval_set.json").read_text(encoding="utf-8"))


def pad(text, width, right=False):
    """按显示宽度补空格（汉字占两格），让表格对齐。同第四章第三节的 pad，默认左对齐。"""
    spaces = " " * (width - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text)))
    return spaces + str(text) if right else str(text) + spaces


def by_type(items, values):
    """按题型分组：返回 {题型: 这一类题的取值列表}，题型按 TYPES 的顺序排列。"""
    groups = {t: [] for t in TYPES}
    for item, value in zip(items, values):
        groups[item["type"]].append(value)
    return {t: v for t, v in groups.items() if v}


if __name__ == "__main__":
    items = load_eval_set()
    chunks, _, _ = gen.cc.dist.load_corpus()
    names = gen.cc.lexical.names_of(chunks)

    print("== 1. 题型分布 ==")
    counts = Counter(x["type"] for x in items)
    for t in TYPES:
        group = [x for x in items if x["type"] == t]
        ids = f"{group[0]['id']}–{group[-1]['id']}" if len(group) > 1 else group[0]["id"]
        print(f"{pad(t, 16)}{counts[t]:>3} 题  题号 {ids}  "
              f"依据条文 {sum(len(x['evidence']) for x in group)} 条  关键点 {sum(len(x['keypoints']) for x in group)} 个")
    print(f"共 {len(items)} 题，其中有依据条文的 {sum(bool(x['evidence']) for x in items)} 题")

    print("\n== 2. 一道题长什么样 ==")
    print(json.dumps(items[1], ensure_ascii=False, indent=2))

    print("\n== 3. 检查标注 ==")
    evidence = [e for x in items for e in x["evidence"]]
    missing = [e for e in evidence if e not in names]
    print(f"依据条文 {len(evidence)} 条，语料里找不到的 {len(missing)} 条{'：' + '、'.join(missing) if missing else ''}")
    checked, unfound = 0, []
    for x in items:
        source = "".join(chunks[names.index(e)].page_content for e in x["evidence"])
        for point, hit in zip(x["keypoints"], metrics.keypoint_hits(source, x["keypoints"])):
            checked += 1
            if not hit:
                unfound.append(f"第 {x['id']} 题“{point}”")
    print(f"关键点 {checked} 个，依据条文里找不到原文的 {len(unfound)} 个{'：' + '、'.join(unfound) if unfound else ''}")
