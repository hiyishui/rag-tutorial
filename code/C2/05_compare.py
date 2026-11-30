"""第二章第二节示例：用 16 个问题比较 8 种分块方式——答案句会不会被切断、能不能检索到、能不能标出条号。

问题和答案句见 data/C2/chunking_eval.json；答案句逐字摘自法规原文。
运行（在项目根目录）：uv run python code/C2/05_compare.py
"""

import json
import re
from importlib import import_module

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

why = import_module("05_why_chunk")
fixed = import_module("05_fixed_size")
splitters = import_module("05_langchain_splitters")
by_article = import_module("05_split_by_article")
EVAL = why.ROOT / "data" / "C2" / "chunking_eval.json"
TOP_K = 3


def split_by_chapter(text):
    """按章切：每章一块；第一章之前的法规名和题注单独一块；不分章的法规整篇一块。"""
    return re.split(r"\n(?=第[一二三四五六七八九十]+章)", text)


def recursive(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=0, separators=splitters.CHINESE_SEPARATORS, keep_separator="end"
    )
    return splitter.split_text(text)


STRATEGIES = {
    "固定 100 字": lambda text: fixed.fixed_size_split(text, 100),
    "固定 200 字": lambda text: fixed.fixed_size_split(text, 200),
    "固定 200 字，重叠 50": lambda text: fixed.fixed_size_split(text, 200, 50),
    "固定 400 字": lambda text: fixed.fixed_size_split(text, 400),
    "固定 800 字": lambda text: fixed.fixed_size_split(text, 800),
    "递归 200 字（中文分隔符）": recursive,
    "按章": split_by_chapter,
    "按条": None,  # 按条切要用到第 1、2 行的法规名和题注，单独处理
}


def make_chunks(strategy):
    texts = []
    for law in why.LAWS:
        if strategy is None:
            texts += [c.page_content for c in by_article.split_law(by_article.load_c1_law(law))]
        else:
            texts += strategy(why.read_law(law))
    return texts


def citable(chunk, item):
    """答案句前面最近的条号，正好是标准答案的条号：读者能据此写出“依据第几条”。"""
    heads = why.ARTICLE.findall(chunk[: chunk.index(item["answer"])])
    return bool(heads) and heads[-1] == item["article"]


def evaluate(chunks, items, questions):
    """返回：答案句被切断的题号、没有命中的题号、命中数、可引用数、前 TOP_K 块的平均字数。"""
    vectors = why.embed(chunks)
    cut = [i for i, item in enumerate(items, 1) if not any(item["answer"] in c for c in chunks)]
    missed, hits, cites, context = [], 0, 0, 0
    for i, (item, question) in enumerate(zip(items, questions), 1):
        top = [chunks[j] for j in np.argsort(-(vectors @ question))[:TOP_K]]
        context += sum(len(c) for c in top)
        found = [c for c in top if item["answer"] in c]
        hits += bool(found)
        cites += any(citable(c, item) for c in found)
        if not found:
            missed.append(i)
    return cut, missed, hits, cites, context / len(items)


def load_eval():
    """读取问题集，并把每个问题先做好嵌入，返回（问题列表，问题向量矩阵）。"""
    items = json.loads(EVAL.read_text(encoding="utf-8"))
    corpus = "\n".join(why.read_law(law) for law in why.LAWS)
    for item in items:  # 答案句在语料里必须恰好出现一次，否则“块里有答案句”就不能说明找对了地方
        if corpus.count(item["answer"]) != 1:
            raise ValueError(f"答案句在语料中出现了 {corpus.count(item['answer'])} 次：{item['answer']}")
    return items, why.embed([item["question"] for item in items])


if __name__ == "__main__":
    items, questions = load_eval()
    total = sum(len(why.read_law(law)) for law in why.LAWS)
    print(f"语料：{len(why.LAWS)} 部法规，共 {total} 字；{len(items)} 个问题，每个问题取相似度最高的前 {TOP_K} 块\n")
    print(f"{'分块方式':<18}{'块数':>5}{'平均字数':>7}{'答案句被切断':>8}{'命中':>5}{'可引用':>5}{'前3块字数':>8}")
    details = {}
    for name, strategy in STRATEGIES.items():
        chunks = make_chunks(strategy)
        cut, missed, hits, cites, context = evaluate(chunks, items, questions)
        if cut or missed:
            details[name] = (cut, missed)
        avg = sum(map(len, chunks)) / len(chunks)
        print(f"{name:<18}{len(chunks):>6}{avg:>9.0f}{len(cut):>11}{hits:>8}{cites:>7}{context:>10.0f}")
    print("\n题号（chunking_eval.json 中的顺序，从 1 开始）：")
    for name, (cut, missed) in details.items():
        print(f"  {name}：答案句被切断 {cut}，没有命中 {missed}")
