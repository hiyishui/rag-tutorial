"""第五章第一节练习 3 参考答案：自动核对回答里的数字——回答里带单位的数字，应该出现在它引用的资料里。

抽出带单位的数字（天、日、个月、年、小时、倍、岁、周）和百分数，中文数字和阿拉伯数字都换成整数再比较。
分别检查第一章的提示词和本节的提示词在“经济补偿怎么算”上的回答，以及本节的提示词在 24 个问题上的回答。
运行（在项目根目录）：uv run python code/C5/work_14_number_check.py
"""

import re
from importlib import import_module

gen = import_module("14_generate")
compare = import_module("14_compare_prompts")
cc, fusion, qc = gen.cc, gen.fusion, compare.qc
NUM = r"[零一二两三四五六七八九十百0-9]+"
QUANTITY = re.compile(rf"百分之({NUM})|({NUM})%|({NUM})个?(?:天|日|月|年|小时|倍|岁|周)")


def to_int(text):
    return int(text) if text.isdigit() else qc.by_article.chinese_number(text.replace("两", "二"))


def numbers(text):
    """文字里带单位的数字和百分数，统一成整数集合。"""
    return {to_int(next(g for g in m.groups() if g)) for m in QUANTITY.finditer(text)}


def check(answer, texts):
    """回答里的数字必须出现在它引用的资料里。texts 是 {资料编号: 条文文字}；返回（资料里没有的数字，含有这些数字的句子）。"""
    source = "".join(texts[n] for n in gen.cited_numbers(answer) if n in texts)
    plain = gen.CITATION.sub("", answer)
    missing = numbers(plain) - numbers(source)
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])", plain) if numbers(s) & missing]
    return sorted(missing), sentences


if __name__ == "__main__":
    retriever = gen.Retriever()
    article_no = [qc.by_article.chinese_number(c.metadata["article"][1:-1]) for c in retriever.chunks]
    question = "公司辞退我，经济补偿怎么算？"
    docs, _ = retriever(question)
    texts = {n: retriever.texts[i] for n, i in enumerate(docs, start=1)}

    def to_numbered(answer):
        """把第一章格式的引用【《法规名》第X条】换成资料编号 [n]；引用的条文不在资料里时换成 [0]。"""
        def replace(m):
            return "".join(f"[{next((n for n, i in enumerate(docs, start=1) if retriever.chunks[i].metadata['title'] == law and article_no[i] == no), 0)}]"
                           for law, no in compare.parse_free_citations(m.group(0)))
        return compare.BRACKET.sub(replace, answer)

    print("== 1. “经济补偿怎么算”的回答 ==")
    for label, system in [("第一章的提示词", compare.CHAPTER1_SYSTEM), ("本节的提示词", gen.SYSTEM)]:
        answer, _ = gen.generate(question, gen.build_context(list(texts.values())), system=system)
        missing, sentences = check(to_numbered(answer) if system == compare.CHAPTER1_SYSTEM else answer, texts)
        print(f"【{label}】资料里没有的数字：{missing or '无'}")
        for sentence in sentences:
            print(f"  {sentence}")

    print("\n== 2. 本节的提示词在 24 个问题上的回答 ==")
    chunks, items, gold = cc.dist.load_corpus()
    questions, _ = fusion.load_questions(chunks, items, gold)
    flagged = 0
    for k, question in enumerate(questions, start=1):
        docs, _ = retriever(question)
        texts = {n: retriever.texts[i] for n, i in enumerate(docs, start=1)}
        answer, _ = gen.generate(question, gen.build_context(list(texts.values())))
        missing, sentences = check(answer, texts)
        if missing:
            flagged += 1
            print(f"第 {k} 题，资料里没有的数字 {missing}：{' '.join(sentences)}")
    print(f"24 题中被标出的有 {flagged} 题")
