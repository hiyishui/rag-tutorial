"""第五章第一节示例：能不能只凭重排分数决定拒答？

用本节的检索链路（第四章的最好做法）给 24 个能回答的问题和 5 个回答不了的问题打分，看最高重排分数能否把两组分开。
运行（在项目根目录）：uv run python code/C5/14_refusal.py
"""

from importlib import import_module

gen = import_module("14_generate")
cc, fusion = gen.cc, gen.fusion

if __name__ == "__main__":
    retriever = gen.Retriever()
    chunks, items, gold = cc.dist.load_corpus()
    questions, _ = fusion.load_questions(chunks, items, gold)
    rows = [(retriever(q)[1][0], "能回答", q) for q in questions]
    rows += [(retriever(x["question"])[1][0], x["type"], x["question"]) for x in gen.load_unanswerable()]

    print("== 1. 最高重排分数最低的 8 个问题 ==")
    for score, kind, question in sorted(rows)[:8]:
        print(f"{score:.3f}  {kind:<4}  {question}")

    print("\n== 2. 如果分数低于阈值就直接拒答 ==")
    for threshold in [0.01, 0.05, 0.1]:
        wrong = sum(kind == "能回答" and score < threshold for score, kind, _ in rows)
        caught = sum(kind == "无依据" and score < threshold for score, kind, _ in rows)
        print(f"阈值 {threshold}：能回答的 24 题里误拒 {wrong} 题；完全没有依据的 4 题里拦下 {caught} 题")
