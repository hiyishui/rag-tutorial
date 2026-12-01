"""第六章第一节示例：差异是真的吗？用配对 bootstrap 给“改进前后的平均差”算 95% 置信区间。

两组对比：检索，原文 → 加上下文（16_retrieval_eval.py 的两种做法）；生成，闭卷 → RAG 的关键点命中比例。
最后用检索的那组数据估算：题数变成 10、37、148 道时，置信区间有多宽。
运行（在项目根目录）：uv run python code/C6/16_bootstrap.py
"""

from importlib import import_module

import numpy as np

rv = import_module("16_retrieval_eval")
ge = import_module("16_generation_eval")
es, metrics = rv.es, rv.metrics


def show(label, before, after):
    diff, lo, hi = metrics.paired_bootstrap(before, after)
    better, worse = sum(a > b for b, a in zip(before, after)), sum(a < b for b, a in zip(before, after))
    print(f"{label}：{np.mean(before):.3f} → {np.mean(after):.3f}，平均差 {diff:+.3f}，95% 置信区间 [{lo:+.3f}, {hi:+.3f}]；"
          f"变好 {better} 题，变差 {worse} 题，不变 {len(before) - better - worse} 题")


if __name__ == "__main__":
    items, golds = rv.load_answerable()
    results = rv.run([x["question"] for x in items], golds)
    plain, ctx = (np.array(results[k][1]) for k in ["原文", "加上下文"])

    print(f"== 1. 检索：原文 → 加上下文（{len(items)} 题）==")
    show("MRR", plain[:, 3], ctx[:, 3])
    show("Recall@3", plain[:, 2], ctx[:, 2])

    print(f"\n== 2. 生成：闭卷 → RAG，每题关键点的命中比例（{len(items)} 题）==")
    records = {r["id"]: r for r in ge.load_answers(es.load_eval_set())}
    closed, rag = [], []
    for x in items:
        scores = ge.judge_rules(x, records[x["id"]])
        closed.append(np.mean(scores["closed_hits"]))
        rag.append(np.mean(scores["rag_hits"]))
    show("关键点", closed, rag)

    print("\n== 3. 题数和区间宽度：假设新题和这 37 题的 MRR 差值分布一样 ==")
    for size in [10, len(items), 4 * len(items)]:
        _, lo, hi = metrics.paired_bootstrap(plain[:, 3], ctx[:, 3], size=size)
        print(f"{size:>4} 题：95% 置信区间 [{lo:+.3f}, {hi:+.3f}]，宽 {hi - lo:.3f}")
