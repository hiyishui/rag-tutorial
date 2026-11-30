"""第四章第三节练习 3 参考答案：按需改写——只在重排分数偏低时才改写，并用改写后的问题重排。

先按上一节的做法检索并重排；最高重排分数低于 0.5 的问题，才调用生成模型改写，用改写后的问题重新检索、重新重排。
运行（在项目根目录）：uv run python code/C4/work_11_conditional.py
"""

from importlib import import_module

qt = import_module("11_query_transform")
cross, fusion = qt.cross, qt.fusion
THRESHOLD = 0.5
UNANSWERABLE = ["离婚时夫妻共同财产怎么分？", "劳务派遣用工的数量不能超过用工总量的多少？",
                "竞业限制最长可以约定几年？", "失业保险金最长能领多久？"]  # 与 work_10_threshold.py 相同


def search(searcher, reranker, query):
    """混合检索 + 用这个查询重排，返回（重排后的下标列表，最高重排分数）。"""
    cand = searcher.hybrid(query)
    order, scores = cross.rerank(reranker, query, [searcher.texts[i] for i in cand])
    return [cand[j] for j in order], float(scores.max())


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = qt.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    searcher = qt.Searcher(chunks)

    print(f"== 1. 24 个能回答的问题：最高重排分数低于 {THRESHOLD} 才改写 ==")
    before, after, calls = [], [], 0
    for q, (question, g) in enumerate(zip(questions, golds)):
        order, top_score = search(searcher, reranker, question)
        before.append(fusion.rank_in(order, g))
        if top_score < THRESHOLD:
            calls += 1
            rewritten = qt.rewrite(question)
            order, new_score = search(searcher, reranker, rewritten)
            print(f"第 {q + 1} 题 {question}（最高分 {top_score:.3f}）→ {rewritten}（最高分 {new_score:.3f}）："
                  f"正确条文从第 {before[-1]} 名变为第 {fusion.rank_in(order, g)} 名")
        after.append(fusion.rank_in(order, g))
    print(f"改写了 {calls} 题；第 1 名命中数 / 前 3 名命中数 / MRR：改写前 {fusion.summary(before)}，按需改写后 {fusion.summary(after)}")

    print("\n== 2. 4 个回答不了的问题：分数都低，也都会触发改写 ==")
    for question in UNANSWERABLE:
        _, top_score = search(searcher, reranker, question)
        rewritten = qt.rewrite(question)
        _, new_score = search(searcher, reranker, rewritten)
        print(f"{question}（最高分 {top_score:.3f}）→ {rewritten}（最高分 {new_score:.3f}）")
