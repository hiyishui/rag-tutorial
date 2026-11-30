"""第四章第二节练习 3 参考答案：能不能用分数判断“资料里没有答案”？比较重排分数和余弦相似度。

在 24 个能回答的问题之外，再加 4 个三部法规都回答不了的问题。
对每个问题，看两个数：所有条文里最高的余弦相似度，以及混合检索前 20 条里最高的重排分数。
运行（在项目根目录）：uv run python code/C4/work_10_threshold.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py

from importlib import import_module  # noqa: E402

cross = import_module("10_cross_encoder")
fusion, lexical, dist = cross.fusion, cross.lexical, cross.dist
UNANSWERABLE = [  # 第一个和劳动法无关；后三个是劳动话题，但答案在三部法规之外
    "离婚时夫妻共同财产怎么分？",
    "劳务派遣用工的数量不能超过用工总量的多少？",
    "竞业限制最长可以约定几年？",
    "失业保险金最长能领多久？",
]

if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = dist.load_corpus()
    answerable, golds = fusion.load_questions(chunks, items, gold)
    questions = answerable + UNANSWERABLE
    texts = [c.page_content for c in chunks]
    bm25, dense = lexical.BM25(texts), dist.similarity_matrix(questions, chunks)

    rows = []
    for q, question in enumerate(questions):
        cand = cross.candidates(bm25, dense[q], question)
        _, scores = cross.rerank(reranker, question, [texts[i] for i in cand])
        rows.append((question, dense[q].max(), scores.max()))

    print("== 1. 4 个回答不了的问题 ==")
    print("最高余弦相似度  最高重排分数  问题")
    for question, cos, rer in rows[len(answerable):]:
        print(f"{cos:>12.3f}{rer:>14.3f}  {question}")

    print("\n== 2. 两组问题的分数范围 ==")
    for label, part in [("能回答的 24 题", rows[:len(answerable)]), ("回答不了的 4 题", rows[len(answerable):])]:
        cos = [r[1] for r in part]
        rer = [r[2] for r in part]
        print(f"{label}：最高余弦相似度 {min(cos):.3f}–{max(cos):.3f}，最高重排分数 {min(rer):.3f}–{max(rer):.3f}")
    low = sorted(rows[:len(answerable)], key=lambda r: r[2])[:3]
    print("能回答的问题里，最高重排分数最低的 3 题：")
    for question, cos, rer in low:
        print(f"{cos:>12.3f}{rer:>14.3f}  {question}")
