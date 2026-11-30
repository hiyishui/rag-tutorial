"""第一章第三节练习 3 参考答案：让检索工具自动带上被引用的条文。

检索到的法条里如果写着“《中华人民共和国劳动法》第四十一条、第四十二条和第四十四条”或“本法第X条”，
就在知识库里找到这些条文，一并返回给智能体，不再指望模型自己想到去查。

运行（在项目根目录）：uv run python code/C1/work_03_expand_refs.py
"""

import re
from importlib import import_module

from langchain.agents import create_agent
from langchain.tools import tool

base = import_module("03_langchain_two_step")
agent_demo = import_module("03_langchain_agent")  # 复用其中的系统提示词和打印函数

vector_store = base.build_vector_store()
INDEX = {(doc.metadata["law"], doc.metadata["article"]): doc for doc in base.load_documents()}
NUMS = r"(?:第[一二三四五六七八九十百零]+条[、和及]?)+"
CITED = re.compile(rf"(《[^》]+》|本法)({NUMS})")


def referenced_docs(doc) -> list:
    """找出一条法条里引用的其他条文，例如“《中华人民共和国劳动法》第四十四条”“本法第四十一条”。"""
    found = []
    for law, numbers in CITED.findall(doc.page_content):
        law = doc.metadata["law"] if law == "本法" else law
        for article in re.findall(r"第[一二三四五六七八九十百零]+条", numbers):
            if (law, article) in INDEX:
                found.append(INDEX[(law, article)])
    return found


@tool
def search_laws(query: str) -> str:
    """在劳动法规知识库中检索与 query 最相关的 3 条法条，并自动带上这些法条引用的条文，返回法条原文。"""
    docs = vector_store.similarity_search(query, k=base.TOP_K)
    for doc in list(docs):
        for ref in referenced_docs(doc):
            if all(ref.metadata != d.metadata for d in docs):  # 去重
                docs.append(ref)
    return base.format_docs(docs)


agent = create_agent(model=base.llm, tools=[search_laws], system_prompt=agent_demo.SYSTEM)

if __name__ == "__main__":
    question = "我退休后被原单位返聘，加班有加班费吗？"
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(f"【问题】{question}")
    agent_demo.print_trace(result["messages"])
