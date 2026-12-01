"""第七章第一节练习 3 参考答案：给工作流加一个“核对数字”的节点。

生成之后，检查回答里带单位的数字是否都在资料里（同 18_compare.py 的 outside_numbers）；
有资料外的数字，就在系统提示词里加一条规则，重新生成一次。在 41 道题上比较加之前和加之后。
本机约 3 分钟；“加之前”的结果读 18_compare.py 的缓存，要先运行过它。
运行（在项目根目录）：uv run python code/C7/work_18_verify_numbers.py
"""

import time
from importlib import import_module

from langgraph.graph import END, START, StateGraph

cmp = import_module("18_compare")
wf, gen, es, retriever, names = cmp.wf, cmp.gen, cmp.es, cmp.retriever, cmp.names
STRICT = gen.SYSTEM + "\n5. 资料里没有写明的数字，包括自己算出来的数字，一律不写。"


class State(wf.State):
    retried: bool  # 是否因为数字重新生成过；核对只做一次，这个字段只用来在最后列出重新生成过的题


def verify(state):
    """回答里有资料外的数字，就用更严格的提示词重新生成一次。"""
    record = {"answer": state["answer"], "sources": [retriever.texts[i] for i in state["docs"]]}
    outside = cmp.outside_numbers(record)
    if not outside:
        return {"steps": state["steps"] + ["核对：数字都在资料里"]}
    docs = state["docs"]
    answer, _ = gen.generate(state["question"], gen.build_context([retriever.texts[i] for i in docs]), system=STRICT)
    return {"answer": gen.render(answer, [names[i] for i in docs]), "retried": True,
            "steps": state["steps"] + [f"核对：资料外的数字 {outside}，重新生成"]}


graph = StateGraph(State)
for name, node in [("retrieve", wf.retrieve), ("check", wf.check), ("generate", wf.generate), ("verify", verify)]:
    graph.add_node(name, node)
graph.add_edge(START, "retrieve")
graph.add_conditional_edges("retrieve", wf.after_retrieve, ["check", "generate"])
graph.add_conditional_edges("check", wf.after_check, ["retrieve", "generate"])
graph.add_edge("generate", "verify")
graph.add_edge("verify", END)
verified = graph.compile()

if __name__ == "__main__":
    items = es.load_eval_set()
    before = cmp.load_results(items)["工作流"]
    after, start = [], time.perf_counter()
    for x in items:
        state = verified.invoke({"question": x["question"], "query": x["question"], "docs": [], "searches": 0,
                                 "steps": [], "answer": "", "retried": False})
        after.append(state)
    print(f"（41 题，用时 {time.perf_counter() - start:.0f} s）")
    runs = {"工作流": [(r["answer"], r["sources"]) for r in before],
            "工作流 + 核对数字": [(s["answer"], [retriever.texts[i] for i in s["docs"]]) for s in after]}
    for label, pairs in runs.items():
        hits = sum(sum(cmp.metrics.keypoint_hits(a, x["keypoints"])) for x, (a, _) in zip(items, pairs) if x["evidence"])
        outside = [x["id"] for x, (a, src) in zip(items, pairs) if cmp.outside_numbers({"answer": a, "sources": src})]
        print(f"{label}：关键点 {hits}/52，有资料外数字的题 {outside or '无'}")
    print("\n重新生成过的题：")
    for x, s in zip(items, after):
        if s["retried"]:
            print(f"第 {x['id']} 题 {s['steps'][-1]}\n  {s['answer']}")
