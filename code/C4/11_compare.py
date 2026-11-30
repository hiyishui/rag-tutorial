"""第四章第三节示例：在 24 个问题上比较改写、多查询、HyDE 三种变换，分别看向量检索、混合检索、混合检索 + 重排三个环节。

重排一律用原问题打分：重排模型判断的是“候选能不能回答用户的问题”，用户的问题就是原问题。
要调用生成模型 72 次（24 题 × 3 种变换），全程约 2 分钟。
运行（在项目根目录）：uv run python code/C4/11_compare.py
"""

import time
import unicodedata
from collections import defaultdict
from importlib import import_module

qt = import_module("11_query_transform")
cross, fusion = qt.cross, qt.fusion


def pad(text, width, right=True):
    """按显示宽度补空格（汉字占两格），让中英文混排的表格对齐。"""
    spaces = " " * (width - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text))
    return spaces + text if right else text + spaces


def ranks_for(searcher, reranker, question, g, dense, candidates):
    """正确条文的三个名次：向量检索（只看 dense 分数）、混合检索、对混合检索的候选重排之后。"""
    texts = searcher.texts
    order, _ = cross.rerank(reranker, question, [texts[i] for i in candidates])  # order 是候选列表里的位置
    return (fusion.rank_in(dense, g), fusion.rank_in(candidates, g),
            fusion.rank_in([candidates[j] for j in order], g))


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = qt.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    searcher = qt.Searcher(chunks)
    n = len(chunks)
    results, seconds, outputs = defaultdict(list), defaultdict(float), {}

    print("== 1. 正确条文排第几（每格依次是：向量检索 / 混合检索 / 混合检索 + 重排；- 表示没进前 20 名）==")
    names = ["原问题", "改写", "多查询", "多查询加权", "HyDE"]
    print("题号" + "".join(pad(name, 12) for name in names) + "  问题")
    for q, (question, g) in enumerate(zip(questions, golds)):
        row = {}
        dense = searcher.dense(question)
        row["原问题"] = ranks_for(searcher, reranker, question, g, fusion.top(dense, n), searcher.hybrid(question, dense))

        start = time.perf_counter()
        rewritten = qt.rewrite(question)
        seconds["改写"] += time.perf_counter() - start
        dense_rw = searcher.dense(rewritten)
        row["改写"] = ranks_for(searcher, reranker, question, g, fusion.top(dense_rw, n), searcher.hybrid(rewritten, dense_rw))

        start = time.perf_counter()
        variants = qt.multi_query(question)
        seconds["多查询"] += time.perf_counter() - start
        queries = [question] + variants  # 保留原问题，作为其中一路
        dense_lists = [fusion.top(searcher.dense(x)) for x in queries]
        hybrid_lists = [searcher.hybrid(x) for x in queries]
        for name, weights in [("多查询", [1] * len(queries)), ("多查询加权", [len(variants)] + [1] * len(variants))]:
            row[name] = ranks_for(searcher, reranker, question, g, qt.weighted_rrf(dense_lists, weights),
                                  qt.weighted_rrf(hybrid_lists, weights)[:fusion.TOP_N])

        start = time.perf_counter()
        hypothetical = qt.hyde(question)
        seconds["HyDE"] += time.perf_counter() - start
        dense_hy = searcher.dense(hypothetical, question)  # 假想条文和原问题的向量取平均
        row["HyDE"] = ranks_for(searcher, reranker, question, g, fusion.top(dense_hy, n),
                                searcher.hybrid(question, dense_hy))  # BM25 一路仍用原问题

        for name, r in row.items():
            results[name].append(r)
        outputs[q + 1] = (rewritten, variants, hypothetical)
        cells = "".join(pad("/".join(str(x or "-") for x in r), 12) for r in row.values())
        print(f"{q + 1:>4}{cells}  {question[:20]}")

    print("\n== 2. 汇总：第 1 名命中数 / 前 3 名命中数 / MRR（24 题）==")
    print(pad("方法", 10, right=False) + "".join(pad(col, 20) for col in ["向量检索", "混合检索", "混合检索 + 重排"]))
    for name, rows in results.items():
        print(pad(name, 10, right=False) + "".join(pad(fusion.summary([r[k] for r in rows]), 20) for k in range(3)))

    print("\n== 3. 两道出了问题的题：大模型生成了什么 ==")
    rewritten, _, _ = outputs[17]
    print(f"第 17 题 {questions[16]}\n  改写：{rewritten}")
    names = qt.lexical.names_of(chunks)
    for label, query in [("原问题", questions[16]), ("改写后", rewritten)]:  # 两批候选都用原问题重排
        cand = searcher.hybrid(query)
        order, scores = cross.rerank(reranker, questions[16], [searcher.texts[i] for i in cand])
        print(f"  {label}的候选重排后前 2 名：" + "，".join(f"{names[cand[j]]} {scores[j]:.3f}" for j in order[:2]))
    _, variants, hypothetical = outputs[18]
    print(f"第 18 题 {questions[17]}")
    for v in variants:
        print(f"  多查询：{v}")
    print(f"  HyDE：{hypothetical}")
    print(f"  正确条文：{searcher.texts[golds[17]]}")

    print("\n== 4. 生成模型平均每题用时 ==")
    for name, total in seconds.items():
        print(f"{name}：{total / len(questions):.2f} s")
