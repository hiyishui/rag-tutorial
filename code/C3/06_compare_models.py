"""第三章第一节示例：不用嵌入、用错模型会怎样——字面匹配、all-minilm、bge-m3 在 16 个问题上的对比。

all-minilm 是 sentence-transformers 的一个 46 MB 小模型，需要先下载：ollama pull all-minilm
（只在本节用到，不需要时可以用 ollama rm all-minilm 删除）。
运行（在项目根目录）：uv run python code/C3/06_compare_models.py
"""

import re
import time
from collections import Counter
from importlib import import_module

import numpy as np

basics = import_module("06_embedding_basics")
dist = import_module("06_score_distribution")


def bigrams(text):
    """字面匹配：把文字拆成相邻两个字的组合（二元组）并计数，只看字面，不理解意思。"""
    text = re.sub(r"\s+", "", text)
    return Counter(text[i : i + 2] for i in range(len(text) - 1))


def lexical_scores(questions, chunks):
    """每个二元组占一维，出现几次就记几；再按余弦相似度比较。返回（相似度矩阵，维数）。"""
    docs = [bigrams(c.page_content) for c in chunks]
    vocab = {gram: i for i, gram in enumerate(sorted({g for d in docs for g in d}))}

    def to_vector(counter):
        vector = np.zeros(len(vocab))
        for gram, count in counter.items():
            if gram in vocab:
                vector[vocab[gram]] = count
        return vector / (np.linalg.norm(vector) or 1)

    d = np.array([to_vector(doc) for doc in docs])
    q = np.array([to_vector(bigrams(question)) for question in questions])
    return q @ d.T, len(vocab)


def ranks(scores, gold):
    """每个问题的正确条文排第几名。分数相同时按最差的名次算：分数不低于它的条文都排在它前面。"""
    return [int((scores[k] >= scores[k, g]).sum()) for k, g in enumerate(gold)]


if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    questions = [item["question"] for item in items]
    scores, size = lexical_scores(questions, chunks)
    results = {"字面匹配（二元组）": (ranks(scores, gold), f"{size}（大部分是 0）", None)}
    no_overlap = [k for k, g in enumerate(gold) if scores[k, g] == 0]  # 和正确条文一个二元组都不重合
    for model in ["all-minilm", basics.EMBEDDING_MODEL]:
        try:
            dims = len(basics.embed(["预热"], model)[0])  # 先调用一次，让模型加载进内存，计时才公平
        except Exception as error:
            print(f"{model} 调用失败（{type(error).__name__}），请先运行：ollama pull {model}")
            continue
        start = time.perf_counter()
        scores = dist.similarity_matrix(questions, chunks, model)
        results[model] = (ranks(scores, gold), dims, time.perf_counter() - start)

    print("== 1. 16 个问题中，正确条文排进前 3 名、排第 1 名的题数 ==")
    for name, (rank, dims, seconds) in results.items():
        cost = f"；为 141 条和 16 个问题算向量用时 {seconds:.1f} 秒" if seconds else ""
        print(f"{name:<12} 前 3 名 {sum(r <= 3 for r in rank):2d} 题，第 1 名 {sum(r == 1 for r in rank):2d} 题；维数 {dims}{cost}")

    print("\n== 2. 逐题看：正确条文在 141 条中排第几 ==")
    print("    " + "".join(f"{name:>14}" for name in results) + "  问题")
    for k, question in enumerate(questions):
        cells = [f"{rank[k]}{'*' if i == 0 and k in no_overlap else ''}" for i, (rank, _, _) in enumerate(results.values())]
        print(f"{k + 1:2d}." + "".join(f"{cell:>16}" for cell in cells) + f"  {question}")
    print("* 字面上和正确条文一个二元组都不重合，得 0 分，与其余 0 分的条文并列，按最后一名计")
