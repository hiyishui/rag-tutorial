"""第五章第一节练习 1 参考答案：正确条文放在资料的第几条，会影响模型引用它吗？

每题取重排后的前 5 条作为资料（正确条文不在其中时，替换第 5 条），把正确条文分别放在第 1、3、5 条，其余按重排顺序排列，
统计模型的回答引用了正确条文的题数。
运行（在项目根目录）：uv run python code/C5/work_14_order.py
"""

from importlib import import_module

gen = import_module("14_generate")
cc, fusion = gen.cc, gen.fusion

if __name__ == "__main__":
    retriever = gen.Retriever()
    chunks, items, gold = cc.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    lists = []
    for question, g in zip(questions, golds):
        docs, _ = retriever(question, k=5)
        others = [i for i in docs if i != g][:4]
        lists.append((question, g, others))
    for position in [1, 3, 5]:
        cited, tokens = 0, 0
        for question, g, others in lists:
            docs = others[:position - 1] + [g] + others[position - 1:]
            answer, usage = gen.generate(question, gen.build_context([retriever.texts[i] for i in docs]))
            cited += position in gen.cited_numbers(answer)
            tokens += usage.prompt_tokens
        print(f"正确条文放在第 {position} 条：24 题中引用了它的有 {cited} 题（提示词平均 {tokens / len(lists):.0f} 个 token）")
