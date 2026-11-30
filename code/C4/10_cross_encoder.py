"""第四章第二节示例：交叉编码器重排——把问题和每条候选放在一起打分，重新排序。

第一阶段用上一节的混合检索取前 20 条候选，第二阶段用重排模型 BAAI/bge-reranker-v2-m3 重新打分。
重排模型第一次运行时从 ModelScope 下载（约 2.3 GB），之后使用本地缓存。
运行（在项目根目录）：uv run python code/C4/10_cross_encoder.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 屏蔽 torch 在 macOS 上一条与本节无关的警告

import time  # noqa: E402
from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
from modelscope import snapshot_download  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

fusion = import_module("09_fusion")
lexical, dist = fusion.lexical, fusion.dist
RERANKER = "BAAI/bge-reranker-v2-m3"


def load_reranker():
    """下载（只在第一次）并加载重排模型；有 Apple 芯片的 GPU（MPS）或 NVIDIA GPU 时自动使用。"""
    return CrossEncoder(snapshot_download(RERANKER), max_length=512)


def rerank(reranker, question, texts):
    """给每条候选打分（0–1，越大越相关），返回（按分数从高到低排列的位置，分数数组）。"""
    scores = reranker.predict([(question, text) for text in texts])
    return [int(j) for j in np.argsort(-scores, kind="stable")], scores  # stable：同分时保持原来的先后顺序


def candidates(bm25, dense_scores, question):
    """第一阶段：上一节的混合检索（BM25 + 向量，RRF 融合），取前 20 条作为候选。"""
    return fusion.rrf([fusion.top(bm25.scores(question)), fusion.top(dense_scores)])[0][:fusion.TOP_N]


if __name__ == "__main__":
    start = time.perf_counter()
    reranker = load_reranker()
    print(f"== 1. 加载重排模型：用时 {time.perf_counter() - start:.1f} s，运行设备 {reranker.device} ==")

    chunks, items, gold = dist.load_corpus()
    names, texts = lexical.names_of(chunks), [c.page_content for c in chunks]
    a21, a44 = texts[gold[0]], texts[gold[4]]  # 《劳动法》第二十一条、第四十四条
    clause = a44.splitlines()[2]  # 第四十四条第（二）项：休息日加班又不能补休
    print("\n== 2. 分数长什么样 ==")
    pairs = [("试用期最长能约定多久？", a21, "第二十一条全文"), ("试用期最长能约定多久？", a44, "第四十四条全文"),
             ("周末加班没有调休，加班费怎么算？", a44, "第四十四条全文"), ("周末加班没有调休，加班费怎么算？", clause, "第四十四条第（二）项"),
             ("休息日加班又不能补休，工资报酬怎么算？", clause, "第四十四条第（二）项")]
    for (question, text, label), score in zip(pairs, reranker.predict([(q, t) for q, t, _ in pairs])):
        print(f"{score:.4f}  {question} ↔ {label}")

    bm25 = lexical.BM25(texts)
    question, g = items[4]["question"], gold[4]  # 第 5 题
    dense = dist.similarity_matrix([question], chunks)[0]
    cand = candidates(bm25, dense, question)
    order, scores = rerank(reranker, question, [texts[i] for i in cand])

    print("\n== 3. 第 5 题：混合检索的前 20 条，重排后的前 5 条 ==")
    print(f"问题：{question}")
    for new_rank, j in enumerate(order[:5], start=1):
        mark = "  ← 正确条文" if cand[j] == g else ""
        print(f"{new_rank}. {scores[j]:.3f}  {names[cand[j]]}（混合检索排第 {j + 1} 名，余弦相似度 {dense[cand[j]]:.3f}）{mark}")
    print(f"其余 15 条的重排分数都在 {scores[order[5:]].max():.3f} 以下")

    print("\n== 4. 打分要多久 ==")
    reranker.predict([(question, texts[0])])  # 预热一次，不计时
    for n in [20, len(texts)]:
        start = time.perf_counter()
        reranker.predict([(question, text) for text in texts[:n]])
        seconds = time.perf_counter() - start
        print(f"给 {n:>3} 条打分：{seconds:.2f} s，平均每条 {seconds / n * 1000:.1f} ms")
