"""第三章第一节示例：分数的高低意味着什么——16 个问题与 141 条法条的相似度分布。

数据沿用第二章第二节：三部法规按条切成 141 块，问题集是 data/C2/chunking_eval.json。
运行（在项目根目录）：uv run python code/C3/06_score_distribution.py
"""

import json
import sys
from importlib import import_module

import numpy as np

basics = import_module("06_embedding_basics")
# 把 code/C2 加进模块搜索路径，才能用 import_module 找到第二章的脚本；路径由本文件的位置算出，从哪个目录运行都可以
sys.path.insert(0, str(basics.ROOT / "code" / "C2"))
by_article = import_module("05_split_by_article")
EVAL = basics.ROOT / "data" / "C2" / "chunking_eval.json"


def load_corpus():
    """返回（141 个条文块，16 个问题，每个问题的正确条文在块列表中的下标）。"""
    chunks = [c for law in by_article.why.LAWS for c in by_article.split_law(by_article.load_c1_law(law))]
    items = json.loads(EVAL.read_text(encoding="utf-8"))
    gold = [
        next(i for i, c in enumerate(chunks)
             if f"《{c.metadata['title']}》" == item["law"] and c.metadata["article"] == item["article"])
        for item in items
    ]
    return chunks, items, gold


def similarity_matrix(questions, chunks, model=basics.EMBEDDING_MODEL):
    """问题 × 条文的余弦相似度矩阵，形状（问题数，条文数）。"""
    q = basics.normalize(basics.embed(questions, model))
    d = basics.normalize(basics.embed([c.page_content for c in chunks], model))
    return q @ d.T


if __name__ == "__main__":
    chunks, items, gold = load_corpus()
    scores = similarity_matrix([item["question"] for item in items], chunks)

    print("== 1. 每个问题：正确条文的分数与名次 ==")
    for k, (item, g) in enumerate(zip(items, gold)):
        rank = int((scores[k] >= scores[k, g]).sum())  # 分数不低于它的都算在前面，和 06_compare_models.py 的口径一致
        others = np.delete(scores[k], g)
        print(f"{k + 1:2d}. 正确条文 {scores[k, g]:.3f}（第 {rank} 名）；其余 {len(others)} 条最高 {others.max():.3f}、"
              f"中位数 {np.median(others):.3f}  {item['question']}")
        if rank > 1:
            top = chunks[int(np.argmax(scores[k]))]
            print(f"      排在它前面的：《{top.metadata['title']}》{top.page_content[:30]}…".replace("\n", "⏎"))

    gold_scores = scores[np.arange(len(items)), gold]
    other_scores = np.concatenate([np.delete(scores[k], g) for k, g in enumerate(gold)])
    print("\n== 2. 汇总：正确条文与其余条文的分数分布 ==")
    print(f"正确条文 {len(gold_scores)} 个分数：{gold_scores.min():.3f}–{gold_scores.max():.3f}，平均 {gold_scores.mean():.3f}")
    print(f"其余条文 {len(other_scores)} 个分数：{other_scores.min():.3f}–{other_scores.max():.3f}，中位数 {np.median(other_scores):.3f}")
    print("分数段        正确条文  其余条文")
    for low in np.arange(0.25, 0.80, 0.05):
        in_bin = lambda s: int(((s >= low) & (s < low + 0.05)).sum())  # noqa: E731
        print(f"{low:.2f}–{low + 0.05:.2f}  {in_bin(gold_scores):>8}  {in_bin(other_scores):>8}")

    print("\n== 3. 如果用固定阈值过滤 ==")
    for threshold in [0.55, 0.60, 0.65]:
        print(f"阈值 {threshold:.2f}：正确条文被挡掉 {int((gold_scores < threshold).sum())} 个，"
              f"其余条文混进来 {int((other_scores >= threshold).sum())} 个")
