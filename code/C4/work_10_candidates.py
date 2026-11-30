"""第四章第二节练习 1 参考答案：候选取多少条合适？N = 5、10、20、40 时，重排后的效果和用时。

每一路各取前 N 名，用 RRF 融合后取前 N 条作为候选，再用交叉编码器重排。
运行（在项目根目录）：uv run python code/C4/work_10_candidates.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py

import time  # noqa: E402
from importlib import import_module  # noqa: E402

cross = import_module("10_cross_encoder")
fusion, lexical, dist = cross.fusion, cross.lexical, cross.dist

if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    texts = [c.page_content for c in chunks]
    bm25, dense = lexical.BM25(texts), dist.similarity_matrix(questions, chunks)
    lex = [bm25.scores(q) for q in questions]

    print("候选数  正确条文在候选里  重排后 第 1 名 / 前 3 名 / MRR  平均每题重排用时")
    for n in [5, 10, 20, 40]:
        ranks, found, seconds = [], 0, 0.0
        for q, (question, g) in enumerate(zip(questions, golds)):
            cand = fusion.rrf([fusion.top(lex[q], n), fusion.top(dense[q], n)])[0][:n]
            found += g in cand
            start = time.perf_counter()
            order, _ = cross.rerank(reranker, question, [texts[i] for i in cand])
            seconds += time.perf_counter() - start
            ranks.append(fusion.rank_in([cand[j] for j in order], g))
        print(f"{n:>6}{found:>13}/{len(questions)}{fusion.summary(ranks):>25}{seconds / len(questions):>14.2f} s")
