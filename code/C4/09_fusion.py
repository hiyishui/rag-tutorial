"""第四章第一节示例：BM25 和向量检索各有所长——用 RRF 和加权两种方法融合，在 24 个问题上比较。

问题分两组：data/C2/chunking_eval.json 的 16 个口语问题，data/C4/exact_eval.json 的 8 个原文措辞或条号问题。
运行（在项目根目录）：uv run python code/C4/09_fusion.py
"""

import json
from collections import defaultdict
from importlib import import_module

import numpy as np

lexical = import_module("09_bm25")
dist = lexical.dist
TOP_N, RRF_K = 20, 60  # 每一路取前 20 名参与融合；RRF 的常数 k 取常用的 60


def load_questions(chunks, items, gold):
    """16 个口语问题 + 8 个原文措辞或条号问题，返回（问题列表，正确条文下标列表）。"""
    exact = json.loads((lexical.ROOT / "data" / "C4" / "exact_eval.json").read_text(encoding="utf-8"))
    index = {(f"《{c.metadata['title']}》", c.metadata["article"]): i for i, c in enumerate(chunks)}
    return [x["question"] for x in items + exact], list(gold) + [index[(x["law"], x["article"])] for x in exact]


def top(scores, n=TOP_N):
    """分数最高的 n 个下标。分数为 0 的不算（BM25 里一个词都没对上），和 Milvus 的做法一致。"""
    return [int(i) for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]


def rrf(ranked_lists, k=RRF_K):
    """RRF：每一路里排第 r 名的文档得 1/(k + r) 分，各路相加，按总分从高到低排。"""
    fused = defaultdict(float)
    for ranked in ranked_lists:
        for r, doc in enumerate(ranked, start=1):
            fused[doc] += 1 / (k + r)
    return sorted(fused, key=fused.get, reverse=True), fused


def weighted(score_lists, weights):
    """加权融合：每一路的前 N 名先把分数缩放到 0–1（最高 1，最低 0），再按权重相加；没进某一路前 N 名的记 0 分。"""
    fused = defaultdict(float)
    for scores, w in zip(score_lists, weights):
        ranked = top(scores)
        if not ranked:  # 这一路一条结果也没有（比如 BM25 一个词都没对上）
            continue
        lo, hi = scores[ranked[-1]], scores[ranked[0]]
        for doc in ranked:
            fused[doc] += w * ((scores[doc] - lo) / (hi - lo) if hi > lo else 1.0)  # 分数全都相同时，都记 1
    return sorted(fused, key=fused.get, reverse=True)


def rank_in(order, g):
    return order.index(g) + 1 if g in order else None  # None：两路的前 N 名都没有它


def summary(ranks):
    hit1 = sum(r == 1 for r in ranks)
    hit3 = sum(r is not None and r <= 3 for r in ranks)
    mrr = np.mean([1 / r if r else 0 for r in ranks])
    return f"{hit1:2d} / {hit3:2d} / {mrr:.3f}"


if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    questions, golds = load_questions(chunks, items, gold)
    bm25, names = lexical.BM25([c.page_content for c in chunks]), lexical.names_of(chunks)
    dense = dist.similarity_matrix(questions, chunks)

    print(f"== 1. 正确条文排第几（融合只在两路各自的前 {TOP_N} 名里找，都没进前 {TOP_N} 名的写作 -）==")
    print("题号  BM25  向量   RRF  加权  问题")
    ranks = defaultdict(list)
    for q, (question, g) in enumerate(zip(questions, golds)):
        lex = bm25.scores(question)
        orders = {"BM25": top(lex, len(chunks)), "向量": top(dense[q], len(chunks)),  # 单路：所有得分大于 0 的条文的完整排名
                  "RRF": rrf([top(lex), top(dense[q])])[0], "加权": weighted([lex, dense[q]], [0.5, 0.5])}
        row = {name: rank_in(order, g) for name, order in orders.items()}
        for name, r in row.items():
            ranks[name].append(r)
        print(f"{q + 1:>3}{''.join(f'{r or "-":>6}' for r in row.values())}  {question[:24]}")

    print("\n== 2. 汇总：第 1 名命中数 / 前 3 名命中数 / MRR ==")
    print("方法        口语 16 题          原文措辞或条号 8 题      全部 24 题")
    for name, r in ranks.items():
        print(f"{name:<6}{summary(r[:16]):>18}{summary(r[16:]):>22}{summary(r):>20}")

    print("\n== 3. RRF 的计算过程：第 5 题 ==")
    q, g = 4, golds[4]
    lex_top, dense_top = top(bm25.scores(questions[q])), top(dense[q])
    order, fused = rrf([lex_top, dense_top])
    print(f"问题：{questions[q]}")
    for doc in order[:5]:
        parts = [f"1/({RRF_K}+{ranked.index(doc) + 1})" for ranked in (lex_top, dense_top) if doc in ranked]
        where = "、".join(f"{label}第 {ranked.index(doc) + 1} 名" for label, ranked in (("BM25 ", lex_top), ("向量 ", dense_top)) if doc in ranked)
        mark = "  ← 正确条文" if doc == g else ""
        print(f"{fused[doc]:.4f} = {' + '.join(parts):<17} {names[doc]}（{where}）{mark}")
