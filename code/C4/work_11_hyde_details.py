"""第四章第三节练习 2 参考答案：HyDE 写出的假想条文和真实条文对不上，为什么有时仍然能找对？

打印 3 道题的假想条文、真实条文，以及正确条文在三种向量下的名次：只用原问题、只用假想条文、两者取平均。
运行（在项目根目录）：uv run python code/C4/work_11_hyde_details.py
"""

from importlib import import_module

qt = import_module("11_query_transform")
fusion = qt.fusion

if __name__ == "__main__":
    chunks, items, gold = qt.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    searcher, n = qt.Searcher(chunks), len(chunks)
    for q in [8, 4, 17]:  # 第 9、5、18 题
        question, g = questions[q], golds[q]
        hypothetical = qt.hyde(question)
        rank = {label: fusion.rank_in(fusion.top(searcher.dense(*texts), n), g)
                for label, texts in [("原问题", [question]), ("假想条文", [hypothetical]), ("取平均", [hypothetical, question])]}
        print(f"第 {q + 1} 题 {question}")
        print(f"  假想条文：{hypothetical}")
        print(f"  真实条文：{searcher.texts[g]}")
        print("  正确条文的向量检索名次：" + "，".join(f"{label}第 {r} 名" for label, r in rank.items()))
