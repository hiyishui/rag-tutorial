"""第五章第一节示例：比较三种提示词——不提要求、第一章的提示词（自己写出法规名和条号）、本节的提示词（引用资料编号）。

24 个能回答的问题：统计拒答、带引用、引用了正确条文、引用了资料以外的条文的题数。
data/C5/unanswerable_eval.json 的 5 个问题：4 个资料里完全没有依据，1 个依据不足。
运行（在项目根目录）：uv run python code/C5/14_compare_prompts.py
"""

import re
from importlib import import_module

gen = import_module("14_generate")
cc, fusion = gen.cc, gen.fusion
qc = import_module("12_query_construction")  # 第四章第四节的法规简称表和中文数字转换
CHAPTER1_SYSTEM = ("你是劳动法问答助手。只依据<资料>中的法条回答，每个结论后用【《法规名》第X条】注明依据；"
                   "资料中找不到依据时，回答“资料中没有找到依据”。")
BRACKET = re.compile(r"【([^】]+)】")
ARTICLE_NO = re.compile(r"第([零一二三四五六七八九十百0-9]+)条")


def parse_free_citations(answer):
    """解析第一章格式的引用：【《劳动法》第41条】【《中华人民共和国劳动法》第四十四条】等写法，统一成“《全称》第X条”。"""
    found = []
    for inner in BRACKET.findall(answer):
        law = qc.find_law(inner)
        for num in ARTICLE_NO.findall(inner):
            number = int(num) if num.isdigit() else qc.by_article.chinese_number(num)
            found.append((law, number))
    return found


if __name__ == "__main__":
    retriever = gen.Retriever()
    names = cc.lexical.names_of(retriever.chunks)
    numbers = [qc.by_article.chinese_number(c.metadata["article"][1:-1]) for c in retriever.chunks]
    chunks, items, gold = cc.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    unanswerable = gen.load_unanswerable()
    prompts = {"不提要求": None, "第一章的提示词": CHAPTER1_SYSTEM, "本节的提示词": gen.SYSTEM}
    contexts = {}
    for question in questions + [x["question"] for x in unanswerable]:
        docs, _ = retriever(question)
        contexts[question] = (docs, gen.build_context([retriever.texts[i] for i in docs]))

    print("== 1. 24 个能回答的问题 ==")
    print("提示词          拒答  带引用  引用了正确条文  引用了资料以外的条文")
    answers = {}
    for label, system in prompts.items():
        refused = cited = correct = outside = 0
        notes = []
        for k, (question, g) in enumerate(zip(questions, golds), start=1):
            docs, context = contexts[question]
            answer, _ = gen.generate(question, context, system=system)
            answers[label, question] = answer
            if system == gen.SYSTEM:  # 引用的是资料编号，换回条文下标；编号超出范围记为 None
                refs = [docs[n - 1] if 1 <= n <= len(docs) else None for n in gen.cited_numbers(answer)]
            else:
                refs = [next((i for i in docs if retriever.chunks[i].metadata["title"] == law and numbers[i] == no), None)
                        for law, no in parse_free_citations(answer)]  # None：引用的条文不在资料里
            refused += gen.REFUSAL in answer and not refs
            cited += bool(refs)
            correct += g in refs
            outside += None in refs
            if refs and g not in refs or gen.REFUSAL in answer and not refs:
                notes.append(f"第 {k} 题{'拒答' if not refs else '没有引用正确条文'}")
        print(f"{label:<12}{refused:>6}{cited:>8}{correct:>14}{outside:>18}  {'；'.join(notes)}")

    print("\n== 2. 5 个回答不了的问题 ==")
    for label, system in prompts.items():
        refused = 0
        for item in unanswerable:
            answer, _ = gen.generate(item["question"], contexts[item["question"]][1], system=system)
            answers[label, item["question"]] = answer
            refused += item["type"] == "无依据" and gen.REFUSAL in answer
        print(f"{label}：4 个完全没有依据的问题，拒答 {refused} 个")
    item = unanswerable[-1]
    print(f"\n依据不足的问题：{item['question']}（{item['note']}）")
    for label in prompts:
        print(f"【{label}】{answers[label, item['question']]}")

    print("\n== 3. 引用有效，内容却不对：第 8 题 ==")
    question = questions[7]
    docs, _ = contexts[question]
    print(f"{question}\n资料：{'；'.join(f'[{n}] {names[i]}' for n, i in enumerate(docs, start=1))}")
    print(f"【本节的提示词】{answers['本节的提示词', question]}")
