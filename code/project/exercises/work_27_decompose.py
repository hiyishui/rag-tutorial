"""第九章第一节练习 1 参考答案：分解为什么没有用？换一种合并方式呢？

只看被拆成两个以上小问题的题，比较三种做法：
  原问题：主方案，不分解；
  轮流取：query.py 的做法，每个小问题各自检索、用小问题重排，再轮流各取一条；
  合并后重排：每个小问题和原问题各取 20 条候选，用 RRF 合并成 20 条，再用原问题重排。
拆分结果取自实验 27_transforms.py 的缓存，要先运行那个实验。约 1 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_27_decompose.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import query as qu  # noqa: E402
from modules import retrieval as rt  # noqa: E402

if __name__ == "__main__":
    base = rt.Retriever()
    cache = json.loads((config.CACHE / "27_transforms.json").read_text(encoding="utf-8"))["decompose"]
    items = [x for x in ev.load_eval_set() if x["evidence"] and not rt.parse(x["question"])[1]]
    split = [(x, [p.strip() for p in cache[x["question"]]["text"].splitlines() if p.strip()]) for x in items]
    split = [(x, parts) for x, parts in split if len(parts) > 1]
    several = sum(len(x["evidence"]) > 1 for x in items)
    print(f"{len(items)} 道没有条号的题里，拆成两个以上小问题的有 {len(split)} 道；这 {len(items)} 道题里有几条依据的是 {several} 道\n")

    ranks = {"原问题": [], "轮流取": [], "合并后重排": []}
    for x, parts in split:
        gold = ev.slots(x)
        orders = {"原问题": [i for i, _ in base.retrieve(x["question"], k=None)["hits"]],
                  "轮流取": [i for i, _ in qu.take_turns([base.rerank(p, [i for i, _ in base.hybrid(p)]) for p in parts])],
                  "合并后重排": [i for i, _ in base.rerank(x["question"], qu.fuse(
                      *([i for i, _ in base.hybrid(q)] for q in [x["question"]] + parts)))]}
        print(f"[{x['id']}] {x['question']}（{len(x['evidence'])} 条依据）")
        for p in parts:
            print(f"    小问题：{p}")
        for m, order in orders.items():
            ranks[m].append(ev.ranks_of(order, gold))
            first = "、".join(order[:3])
            shown = "/".join(str(r) if r and r <= 20 else "-" for r in ranks[m][-1])
            print(f"    {m}：依据排 {shown}；前 3 名 {first}")

    print(f"\n== 这 {len(split)} 道题的 Recall@5 / MRR ==")
    for m, rk in ranks.items():
        print(f"{m}：{np.mean([ev.recall_at(r) for r in rk]):.3f} / {np.mean([ev.reciprocal_rank(r) for r in rk]):.3f}")
