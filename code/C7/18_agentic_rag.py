"""第七章第一节示例：Agentic RAG——把检索做成工具，让模型自己决定查不查、查什么、查几次。

本文件定义两个工具（检索 search_laws、按条号取条文 get_article）和智能体 agent，供本节其他脚本复用。
检索沿用第五章的链路：条文加上下文，混合检索取 20 条，重排后取前 3 条。
直接运行时，看智能体在三道题上各做了什么：一句问候；第 25 题，要顺着引用再查一条；第 30 题，一句话问了两件事。
运行（在项目根目录）：uv run python code/C7/18_agentic_rag.py
"""

import os
import re
import sys
import time
from importlib import import_module
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / "C5"), str(ROOT / "code" / "C6")]  # 复用第五章的检索、第六章的评测集
gen = import_module("14_generate")
es = import_module("16_eval_set")
qc = import_module("12_query_construction")  # 第四章第四节的法规简称表和中文数字转换
llm = ChatOpenAI(model=os.environ["MODEL_NAME"], base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"],
                 temperature=0, seed=42, reasoning_effort=os.getenv("REASONING_EFFORT") or None)
retriever = gen.Retriever()
names = gen.cc.lexical.names_of(retriever.chunks)
BY_NUMBER = {(c.metadata["title"], qc.by_article.chinese_number(c.metadata["article"][1:-1])): i
             for i, c in enumerate(retriever.chunks)}  # （法规全称，条号数字）→ 条文下标
SYSTEM = ("你是劳动法问答助手。法规库里有三部法规：《中华人民共和国劳动法》《职工带薪年休假条例》《超龄劳动者基本权益保障暂行规定》。\n"
          "1. 回答劳动法问题前，先用 search_laws 检索；问题里有几件事，就分别检索；\n"
          "2. 检索到的法条写明要依照或遵守另一条法条时，用 get_article 取出那一条；\n"
          "3. 只依据检索到的法条回答，每句话末尾用【《法规名》第X条】注明依据；\n"
          f"4. 检索不到依据时，只回答“{gen.REFUSAL}”。")


@tool
def search_laws(query: str) -> str:
    """在劳动法规库中检索与 query 最相关的 3 条法条，返回原文（每条开头是法规名、章名和条号）。query 写成一个完整的问题。"""
    docs, _ = retriever(query)
    return "\n\n".join(retriever.texts[i] for i in docs)


@tool
def get_article(law: str, article: str) -> str:
    """按法规名和条号取出一条法条原文。law 是法规名，全称或简称都可以，如“劳动法”；article 是条号，如“第四十四条”或“44”。"""
    full = qc.find_law(law)
    m = re.search(r"\d+|[零一二三四五六七八九十百]+", article)
    number = None if m is None else int(m.group()) if m.group().isdigit() else qc.by_article.chinese_number(m.group())
    if (full, number) not in BY_NUMBER:
        return f"没有找到{law}{article}。法规库里只有三部法规，请检查法规名和条号。"
    return retriever.texts[BY_NUMBER[full, number]]


agent = create_agent(model=llm, tools=[search_laws, get_article], system_prompt=SYSTEM)


def thinking_agent():
    """同样的智能体，但打开思考（reasoning_effort="medium"，见第六章第一节）。"""
    return create_agent(model=llm.model_copy(update={"reasoning_effort": "medium"}), tools=[search_laws, get_article],
                        system_prompt=SYSTEM)


def run(question, agent=agent):
    """让智能体回答一个问题，返回（回答，消息列表，用时秒数）。"""
    start = time.perf_counter()
    messages = agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"]
    return messages[-1].content, messages, time.perf_counter() - start


def tool_calls(messages):
    """消息列表里的全部工具调用：[(工具名, 参数), ...]。"""
    return [(call["name"], call["args"]) for m in messages if m.type == "ai" for call in m.tool_calls]


def print_trace(messages):
    """按顺序打印每一步：调用了什么工具、工具返回了哪几条、最后怎么回答。"""
    for m in messages[1:]:
        if m.type == "ai" and m.tool_calls:
            for call in m.tool_calls:
                print(f"【调用工具】{call['name']}({call['args']})")
        elif m.type == "tool":
            heads = [line for line in m.content.splitlines() if re.match(r"第\S+?条", line)]
            print(f"【工具返回】{'；'.join(h.split()[0][:12] for h in heads) or m.content[:40]}")
        else:
            print(f"【回答】{m.content}")


if __name__ == "__main__":
    items = {x["id"]: x for x in es.load_eval_set()}
    for question in ["你好，你是谁？", items[25]["question"], items[30]["question"]]:
        answer, messages, seconds = run(question)
        print(f"\n【问题】{question}（{len(messages)} 条消息，调用模型 {sum(m.type == 'ai' for m in messages)} 次，{seconds:.1f} 秒）")
        print_trace(messages)
