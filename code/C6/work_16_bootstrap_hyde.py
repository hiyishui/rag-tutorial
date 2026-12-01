"""第六章第一节练习 3 参考答案：HyDE 的提升是真的吗？用配对 bootstrap 检验第四章第三节的两个结论。

两种条文：原文（第四章第三节的设置）；加上下文（第五章的检索链路）。每种条文看两个环节：
纯向量检索，只按向量相似度排序；完整链路，混合检索取 20 条再重排。
比较向量一路的查询：原问题的向量；HyDE 假想条文和原问题的平均向量（BM25 一路和重排仍用原问题，同第四章第三节）。
37 题各调用一次生成模型写假想条文，本机约 2 分钟。
运行（在项目根目录）：uv run python code/C6/work_16_bootstrap_hyde.py
"""

from importlib import import_module

import numpy as np

rv = import_module("16_retrieval_eval")
metrics, cc, basics, cross, fusion, qt = rv.metrics, rv.cc, rv.basics, rv.cross, rv.fusion, rv.gen.qt


def show(label, before, after):
    diff, lo, hi = metrics.paired_bootstrap(before, after)
    changed = sum(a != b for a, b in zip(before, after))
    print(f"{label}：MRR {np.mean(before):.3f} → {np.mean(after):.3f}，平均差 {diff:+.3f}，"
          f"95% 置信区间 [{lo:+.3f}, {hi:+.3f}]；名次有变化的 {changed} 题")


if __name__ == "__main__":
    items, golds = rv.load_answerable()
    questions = [x["question"] for x in items]
    chunks, _, _ = cc.dist.load_corpus()
    reranker, n = cross.load_reranker(), len(chunks)

    plain = basics.normalize(basics.embed(questions))
    hyde = []
    for question in questions:
        v = basics.normalize(basics.embed([qt.hyde(question), question])).mean(axis=0)  # 假想条文和原问题的向量取平均
        hyde.append(v / np.linalg.norm(v))
    hyde = np.array(hyde)

    def rr(orders):
        return [metrics.reciprocal_rank(metrics.ranks_of(o, g)) for o, g in zip(orders, golds)]

    print(f"== 原问题 → HyDE（{len(items)} 题）==")
    for label, texts in [("原文", [c.page_content for c in chunks]), ("加上下文", [cc.with_context(c) for c in chunks])]:
        index = cc.Index(texts, list(range(n)), n)
        show(f"{label}，纯向量检索", *(rr([fusion.top(index.dense_scores(v), n) for v in vectors]) for vectors in (plain, hyde)))
        show(f"{label}，完整链路", *(rr(rv.rerank_orders(index, texts, reranker, questions, vectors)) for vectors in (plain, hyde)))
