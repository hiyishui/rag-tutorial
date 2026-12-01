"""第七章第一节示例：把关键步骤写进流程——用 LangGraph 搭一个“检索、判断够不够、补充检索、生成”的工作流。

和自由的智能体不同，这里每一步做什么由代码决定，模型只负责两件事：判断资料够不够（不够时写出补充检索的问题），以及生成回答。
检索时，程序会自动带上检索结果里引用的条文（如“应当遵守《中华人民共和国劳动法》……第四十四条”），不指望模型想到去查。
直接运行时，看工作流在第 25、30 题上走了哪几步。
运行（在项目根目录）：uv run python code/C7/18_workflow.py
"""

import json
import re
import time
from importlib import import_module
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

ar = import_module("18_agentic_rag")
gen, qc, retriever, names = ar.gen, ar.qc, ar.retriever, ar.names
qt = gen.qt  # 第四章第三节的 OpenAI 客户端和模型设置
MAX_SEARCHES = 2  # 最多检索 2 次：第一次用原问题，资料不够时再补 1 次
CITED = re.compile(r"(《[^》]+》|本法)((?:第[零一二三四五六七八九十百]+条[、和及]?)+)")
CHECK = ("判断下面的资料能不能回答问题的每一部分。\n"
         "能回答，enough 为 true，query 为空字符串；有一部分在资料里完全没有涉及，enough 为 false，"
         "并在 query 里写一个检索问题，只问缺的那一部分。\n\n<资料>\n{context}\n</资料>\n\n问题：{question}")
CHECK_SCHEMA = {"type": "object", "properties": {"enough": {"type": "boolean"}, "query": {"type": "string"}},
                "required": ["enough", "query"], "additionalProperties": False}


class State(TypedDict):
    question: str
    query: str  # 这一次检索用的问题
    docs: list[int]  # 已经拿到的条文下标，按拿到的先后排列
    searches: int  # 已经检索了几次
    steps: list[str]  # 每一步做了什么，供打印
    answer: str


def references(i):
    """第 i 条条文里引用的其他条文的下标，例如“《中华人民共和国劳动法》第四十一条、第四十二条”“本法第二十六条”。"""
    found = []
    for law, numbers in CITED.findall(retriever.chunks[i].page_content):
        full = retriever.chunks[i].metadata["title"] if law == "本法" else law.strip("《》")
        for num in re.findall(r"第([零一二三四五六七八九十百]+)条", numbers):
            key = (full, qc.by_article.chinese_number(num))
            if key in ar.BY_NUMBER:
                found.append(ar.BY_NUMBER[key])
    return found


def retrieve(state):
    """检索一次，再带上这几条引用的条文；已经拿到的不重复添加。"""
    hits, _ = retriever(state["query"])
    docs, added = list(state["docs"]), []
    for i in hits + [r for h in hits for r in references(h)]:
        if i not in docs:
            docs.append(i)
            added.append(names[i])
    step = f"检索“{state['query']}”，新增 {'、'.join(added) or '无'}"
    return {"docs": docs, "searches": state["searches"] + 1, "steps": state["steps"] + [step]}


def check(state):
    """让模型判断资料够不够；不够时给出补充检索的问题。"""
    context = gen.build_context([retriever.texts[i] for i in state["docs"]])
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": CHECK.format(context=context, question=state["question"])}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "check", "schema": CHECK_SCHEMA}},
        **qt.EXTRA)
    result = json.loads(resp.choices[0].message.content)
    step = "判断：资料够了" if result["enough"] else f"判断：资料不够，补充检索“{result['query']}”"
    return {"query": "" if result["enough"] else result["query"], "steps": state["steps"] + [step]}


def after_retrieve(state):
    """已经检索满 MAX_SEARCHES 次就直接生成，不再判断；否则先判断资料够不够。"""
    return "check" if state["searches"] < MAX_SEARCHES else "generate"


def after_check(state):
    """资料够了就生成；不够就用补充的问题再检索。"""
    return "retrieve" if state["query"] else "generate"


def generate(state):
    """用第五章第一节的提示词生成回答，把 [n] 换成【《法规名》第X条】。"""
    docs = state["docs"]
    answer, _ = gen.generate(state["question"], gen.build_context([retriever.texts[i] for i in docs]))
    return {"answer": gen.render(answer, [names[i] for i in docs]), "steps": state["steps"] + [f"生成：资料共 {len(docs)} 条"]}


graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("check", check)
graph.add_node("generate", generate)
graph.add_edge(START, "retrieve")
graph.add_conditional_edges("retrieve", after_retrieve, ["check", "generate"])
graph.add_conditional_edges("check", after_check, ["retrieve", "generate"])
graph.add_edge("generate", END)
workflow = graph.compile()


def run(question):
    """走一遍工作流，返回（回答，最终状态，用时秒数）。"""
    start = time.perf_counter()
    state = workflow.invoke({"question": question, "query": question, "docs": [], "searches": 0, "steps": [], "answer": ""})
    return state["answer"], state, time.perf_counter() - start


if __name__ == "__main__":
    items = {x["id"]: x for x in ar.es.load_eval_set()}
    for qid in [25, 30]:
        answer, state, seconds = run(items[qid]["question"])
        print(f"\n【问题】{items[qid]['question']}（{seconds:.1f} 秒）")
        for step in state["steps"]:
            print(f"  {step}")
        print(f"【回答】{answer}")
