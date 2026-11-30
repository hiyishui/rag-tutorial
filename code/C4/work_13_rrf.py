"""第四章第五节练习 2 参考答案：加了上下文后，第 18 题的混合检索从第 3 名掉到第 12 名，BM25 却仍把它排第 1，为什么？

打印第 18 题在两种索引下的 BM25 名次、向量检索名次，以及 RRF 融合后前 3 名和正确条文的得分构成。
运行（在项目根目录）：uv run python code/C4/work_13_rrf.py
"""

from importlib import import_module

cc = import_module("13_contextual_chunks")
fusion, basics = cc.fusion, cc.basics

if __name__ == "__main__":
    chunks, questions, golds = cc.load_eval()
    names, owners = cc.lexical.names_of(chunks), list(range(len(chunks)))
    question, g = questions[17], golds[17]
    qv = basics.normalize(basics.embed([question]))[0]
    for label, texts in [("原文", [c.page_content for c in chunks]), ("加上下文", [cc.with_context(c) for c in chunks])]:
        index = cc.Index(texts, owners, len(chunks))
        bm25, dense = fusion.top(index.bm25_scores(question)), fusion.top(index.dense_scores(qv))
        order, fused = fusion.rrf([bm25, dense])
        full_dense = fusion.top(index.dense_scores(qv), len(chunks))
        print(f"== {label}：BM25 第 {fusion.rank_in(bm25, g)} 名，向量检索第 {fusion.rank_in(full_dense, g)} 名，融合后第 {fusion.rank_in(order, g)} 名 ==")
        for doc in order[:3] + ([g] if g not in order[:3] else []):
            parts = [f"{route}第 {ranked.index(doc) + 1} 名" for route, ranked in [("BM25 ", bm25), ("向量 ", dense)] if doc in ranked]
            print(f"  {fused[doc]:.4f}  {names[doc]}（{'，'.join(parts)}）{'  ← 正确条文' if doc == g else ''}")
