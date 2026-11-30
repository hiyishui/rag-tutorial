"""第四章第一节练习 3 参考答案：加权融合里，BM25 的权重取多少合适？

BM25 的权重 w 从 0 到 1，每次加 0.1，向量的权重是 1 - w；在 24 个问题上分别统计。
运行（在项目根目录）：uv run python code/C4/work_09_weight_sweep.py
"""

from importlib import import_module

import numpy as np

fusion = import_module("09_fusion")
lexical, dist = fusion.lexical, fusion.dist

if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    bm25 = lexical.BM25([c.page_content for c in chunks])
    lex = [bm25.scores(q) for q in questions]
    dense = dist.similarity_matrix(questions, chunks)

    print("BM25 的权重  口语 16 题          原文措辞或条号 8 题    全部 24 题")
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        ranks = [fusion.rank_in(fusion.weighted([lex[q], dense[q]], [w, 1 - w]), g) for q, g in enumerate(golds)]
        print(f"{w:>8.1f}{fusion.summary(ranks[:16]):>20}{fusion.summary(ranks[16:]):>20}{fusion.summary(ranks):>18}")
