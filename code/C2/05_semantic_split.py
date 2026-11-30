"""第二章第二节示例：语义分块——在相邻两句意思“跳开”的地方切开，看切点能和条文边界对上多少。

数据：《超龄劳动者基本权益保障暂行规定》正文。条文边界是已知的，正好拿来检验语义分块。
运行（在项目根目录）：uv run python code/C2/05_semantic_split.py
"""

import re
from importlib import import_module

import numpy as np

why = import_module("05_why_chunk")


def to_sentences(text):
    """按“。”“；”断句；同时记下每一句是不是某一条的第一句。"""
    sentences, starts = [], []
    for line in text.splitlines():
        parts = [p for p in re.split(r"(?<=[。；])", line) if p]
        for i, sentence in enumerate(parts):
            sentences.append(sentence)
            starts.append(i == 0 and bool(why.ARTICLE.match(line)))
    return sentences, np.array(starts)


if __name__ == "__main__":
    body = "\n".join(why.read_law("overage_workers_rules.txt").splitlines()[2:])
    sentences, starts = to_sentences(body)
    vectors = why.embed(sentences)
    similarity = np.sum(vectors[:-1] * vectors[1:], axis=1)  # 第 i 句与第 i+1 句的相似度
    boundary = starts[1:]  # 第 i+1 句是某一条的开头，说明第 i 句与第 i+1 句之间是条文边界

    print("== 1. 断句，计算相邻两句的相似度 ==")
    print(f"{len(sentences)} 句，相邻句之间共 {len(similarity)} 处，其中 {boundary.sum()} 处是条文边界")
    print(f"相邻句相似度的平均值：条文边界处 {similarity[boundary].mean():.3f}，同一条内部 {similarity[~boundary].mean():.3f}")

    print("\n== 2. 在相似度最低的 k 处切开 ==")
    for k in [2, 10, 23, 30]:
        cut = np.zeros_like(boundary)
        cut[np.argsort(similarity)[:k]] = True
        hit = int((cut & boundary).sum())
        print(f"切 {k:2d} 刀，得到 {k + 1:2d} 块：{hit:2d} 刀落在条文边界，{k - hit:2d} 刀切进了条文内部，"
              f"漏掉 {boundary.sum() - hit:2d} 个条文边界")

    print("\n== 3. 实际做法：定一个相似度阈值，低于它就切 ==")
    for threshold in [0.60, 0.65, 0.70, 0.75]:
        cut = similarity < threshold
        hit = int((cut & boundary).sum())
        print(f"阈值 {threshold:.2f}：切 {int(cut.sum()):2d} 刀，{hit:2d} 刀落在条文边界，{int(cut.sum()) - hit:2d} 刀切进了条文内部")

    print("\n== 4. 切 23 刀时，切进条文内部的位置 ==")
    for i in sorted(np.argsort(similarity)[:23]):
        if not boundary[i]:
            print(f"相似度 {similarity[i]:.3f}：…{sentences[i][-14:]}‖{sentences[i + 1][:14]}…")
