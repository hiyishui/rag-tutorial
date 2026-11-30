"""第一章第三节示例：用 LangChain 的 create_agent 实现智能体式 RAG——由模型决定要不要检索、检索什么。

运行（在项目根目录）：uv run python code/C1/03_langchain_agent.py
"""

import time
from importlib import import_module

from langchain.agents import create_agent
from langchain.tools import tool

# 文件名以数字开头，不能写成 import 语句，改用 import_module 复用两步式示例里的模型和建库函数
base = import_module("03_langchain_two_step")
vector_store = base.build_vector_store()

QUESTIONS = ["你好，你是谁？", "我退休后被原单位返聘，加班有加班费吗？"]
SYSTEM = (
    "你是劳动法问答助手，可以用 search_laws 工具检索劳动法规原文。回答劳动法问题前先检索；"
    "如果检索到的法条写明要依照或遵守另一条法条，而那一条还没有检索到，就用“法规名+条号”再检索一次。"
    "只依据检索到的法条回答，每个结论后用【《法规名》第X条】注明依据；检索不到依据时，回答“资料中没有找到依据”。"
)


@tool
def search_laws(query: str) -> str:
    """在劳动法规知识库中检索与 query 最相关的 3 条法条，返回法条原文。
    query 可以是问题，也可以是“《中华人民共和国劳动法》第四十四条”这样的法规名加条号。"""
    return base.format_docs(vector_store.similarity_search(query, k=base.TOP_K))


def print_trace(messages: list) -> None:
    """按顺序打印智能体的每一步：调用了什么工具、工具返回了哪几条、最后怎么回答。"""
    for msg in messages:
        if msg.type == "ai" and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"【调用工具】{call['name']}({call['args']})")
        elif msg.type == "tool":
            titles = [block.split("\u3000")[0] for block in msg.content.split("\n\n")]
            print(f"【工具返回】{'、'.join(titles)}")
        elif msg.type == "ai":
            print(f"【回答】{msg.content}")


agent = create_agent(model=base.llm, tools=[search_laws], system_prompt=SYSTEM)

if __name__ == "__main__":
    for question in QUESTIONS:
        start = time.time()
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(f"\n【问题】{question}（{len(result['messages'])} 条消息，{time.time() - start:.1f} 秒）")
        print_trace(result["messages"])
