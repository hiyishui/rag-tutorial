"""第五章第二节示例：用 LangGraph 管理多轮对话——每个会话（thread_id）的对话历史由检查点（checkpointer）自动保存。

图里有两个节点：改写追问（condense）、检索并生成（answer），做法沿用 15_conversation.py。
InMemorySaver 把每个会话的状态存在内存里；用同一个 thread_id 再次调用时，图会接着这个会话上次的状态继续。
运行（在项目根目录）：uv run python code/C5/15_langgraph_chat.py
"""

from importlib import import_module
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

conv = import_module("15_conversation")
gen = conv.gen


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话记录；add_messages 表示新消息追加在后面，而不是覆盖
    standalone: str  # 改写后的问题
    carry: list[int]  # 上一轮回答引用过的条文下标


def to_pairs(messages):
    """消息列表（用户、助手交替）配成（问题，回答）对；回答去掉引用标记，作为下一轮的对话历史。"""
    return [(messages[i].content, conv.strip_citations(messages[i + 1].content)) for i in range(0, len(messages) - 1, 2)]


def build_app(retriever):
    names = gen.cc.lexical.names_of(retriever.chunks)

    def condense(state):
        *past, latest = state["messages"]
        return {"standalone": conv.condense(to_pairs(past), latest.content)}

    def answer(state):
        *past, latest = state["messages"]
        reply, docs, _ = conv.answer(retriever, to_pairs(past), latest.content, state["standalone"], state.get("carry", []))
        return {"messages": [AIMessage(gen.render(reply, [names[i] for i in docs]))], "carry": conv.cited(reply, docs)}

    graph = StateGraph(ChatState)
    graph.add_node("condense", condense)
    graph.add_node("answer", answer)
    graph.add_edge(START, "condense")
    graph.add_edge("condense", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    app = build_app(gen.Retriever())
    turns = [("用户甲", "周末加班没有调休，加班费怎么算？"), ("用户乙", "退休返聘的人，公司要给交工伤保险吗？"),
             ("用户甲", "那国庆节呢？"), ("用户乙", "那医保呢？")]
    for thread, question in turns:  # 两个用户的对话交替进行
        config = {"configurable": {"thread_id": thread}}
        result = app.invoke({"messages": [HumanMessage(question)]}, config)  # 只传这一轮的新问题
        print(f"[{thread}] {question}\n  改写：{result['standalone']}\n  回答：{result['messages'][-1].content}")
    for thread in ["用户甲", "用户乙"]:
        messages = app.get_state({"configurable": {"thread_id": thread}}).values["messages"]
        print(f"{thread}的会话里保存了 {len(messages)} 条消息：{'、'.join(type(m).__name__ for m in messages)}")
