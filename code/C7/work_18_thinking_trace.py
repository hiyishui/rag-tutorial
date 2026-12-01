"""第七章第一节练习 1 参考答案：打开思考后，智能体在第 25、30 题上的做法有什么变化？

用 18_agentic_rag.py 的 thinking_agent()，打印每一步的工具调用和回答。本机约 40 秒。
运行（在项目根目录）：uv run python code/C7/work_18_thinking_trace.py
"""

from importlib import import_module

ar = import_module("18_agentic_rag")

if __name__ == "__main__":
    items = {x["id"]: x for x in ar.es.load_eval_set()}
    agent = ar.thinking_agent()
    for qid in [25, 30]:
        answer, messages, seconds = ar.run(items[qid]["question"], agent)
        print(f"\n【问题】{items[qid]['question']}（调用模型 {sum(m.type == 'ai' for m in messages)} 次，{seconds:.1f} 秒）")
        ar.print_trace(messages)
