"""第五章第二节示例：多轮对话 RAG——追问常常省略前文，检索前先结合对话历史把它改写成完整的问题。

本文件定义对话历史的格式、追问改写、带历史的生成等函数，供本节其他脚本复用。
检索和生成沿用第五章第一节的 14_generate.py。
直接运行时，先看追问单独拿去检索会怎样；再走一遍“加班费”这段三轮对话，看每一轮怎样改写、检索到什么、回答了什么。
运行（在项目根目录）：uv run python code/C5/15_conversation.py
"""

import json
import re
from importlib import import_module

gen = import_module("14_generate")
qt = gen.qt
CONDENSE = ("下面是用户和劳动法问答助手的对话，以及用户的新问题。新问题可能省略了前面说过的内容，"
            "或者用了“那”“他们”“这期间”之类的指代。请把新问题改写成一个不看对话也能看懂的完整问题，用于检索法条。"
            "新问题本身已经完整时，原样输出。只输出改写后的问题。\n\n对话：\n{history}\n\n新问题：{question}")


def strip_citations(answer):
    """去掉回答里的引用标记再存进历史：下一轮的资料会重新编号，旧的编号会让模型混淆，模型还会模仿历史里的格式。"""
    return re.sub(r"\s*(\[\d+\]|【[^】]*】)", "", answer)


def format_history(history, max_answer_chars=100):
    """对话历史写成“用户：…/助手：…”的文字；助手的回答只保留前 100 字，改写追问用不着全文。"""
    lines = []
    for question, answer in history:
        lines += [f"用户：{question}", f"助手：{answer[:max_answer_chars]}"]
    return "\n".join(lines)


def condense(history, question):
    """把追问改写成完整的问题。没有历史时不用改写。"""
    if not history:
        return question
    return qt.chat(CONDENSE.format(history=format_history(history), question=question))


def retrieve(retriever, query):
    """和第五章第一节的 Retriever 相同：混合检索取 20 条候选，再重排。返回全部 20 条的下标，方便看正确条文排第几。"""
    qv = gen.basics.normalize(gen.basics.embed([query]))[0]
    index, fusion = retriever.index, gen.fusion
    cand = fusion.rrf([fusion.top(index.bm25_scores(query)), fusion.top(index.dense_scores(qv))])[0][:fusion.TOP_N]
    order, _ = gen.cross.rerank(retriever.reranker, query, [retriever.texts[i] for i in cand])
    return [cand[j] for j in order]


def answer(retriever, history, question, standalone, carry=()):
    """用改写后的问题检索前 3 条，再补上 carry（上一轮回答引用过的条文），带上对话历史生成。

    返回（回答，交给模型的条文下标，提示词 token 数）。
    """
    docs = retrieve(retriever, standalone)[:gen.TOP_K]
    docs += [i for i in carry if i not in docs]
    messages = [{"role": "system", "content": gen.SYSTEM}]
    for past_question, past_answer in history:
        messages += [{"role": "user", "content": past_question}, {"role": "assistant", "content": past_answer}]
    context = gen.build_context([retriever.texts[i] for i in docs])
    messages.append({"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{question}"})
    resp = qt.llm.chat.completions.create(model=qt.MODEL, messages=messages, temperature=0, seed=42, **qt.EXTRA)
    return resp.choices[0].message.content.strip(), docs, resp.usage.prompt_tokens


def cited(reply, docs):
    """回答引用了哪些条文：把资料编号换回条文下标。下一轮把它们当作 carry 继续交给模型。"""
    return [docs[n - 1] for n in gen.cited_numbers(reply) if 1 <= n <= len(docs)]


def load_dialogues():
    return json.loads((gen.ROOT / "data" / "C5" / "dialogue_eval.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    dialogue = load_dialogues()[0]
    follow_up = dialogue["turns"][1]
    target = names.index(follow_up["law"] + follow_up["article"])
    order = retrieve(retriever, follow_up["question"])
    print("== 1. 追问单独拿去检索 ==")
    print(f"{follow_up['question']} → 前 3 条：{'、'.join(names[i] for i in order[:gen.TOP_K])}")
    print(f"正确条文{names[target]}排第 {order.index(target) + 1} 名")

    print("\n== 2. 先改写再检索，并沿用上一轮回答引用过的条文 ==")
    history, carry = [], []
    for turn in dialogue["turns"]:
        standalone = condense(history, turn["question"])
        reply, docs, tokens = answer(retriever, history, turn["question"], standalone, carry)
        print(f"用户：{turn['question']}\n  改写：{standalone}\n  检索到：{'、'.join(names[i] for i in docs[:gen.TOP_K])}")
        if len(docs) > gen.TOP_K:
            print(f"  沿用上一轮：{'、'.join(names[i] for i in docs[gen.TOP_K:])}")
        print(f"  回答（提示词 {tokens} 个 token）：{gen.render(reply, [names[i] for i in docs])}")
        carry = cited(reply, docs)
        history.append((turn["question"], strip_citations(reply)))
