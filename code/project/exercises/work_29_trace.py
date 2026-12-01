"""第九章第三节练习 1 参考答案：一步一步看工作流怎么走。

编译好的图，invoke 只返回最后的状态；stream(stream_mode="updates") 每走完一个节点产出一次，内容是这个节点返回的更新。
先打印图的结构（Mermaid 格式），再看第 37 题每走一个节点，状态里哪些字段变了。
要先运行过 main.py build-index。运行（在 code/project/ 目录下）：uv run python exercises/work_29_trace.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import agent as ag  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import retrieval as rt  # noqa: E402

if __name__ == "__main__":
    workflow = ag.Workflow(rt.Retriever())
    print(workflow.graph.get_graph().draw_mermaid())
    question = next(x["question"] for x in ev.load_eval_set() if x["id"] == 37)
    print(f"== {question} ==")
    for update in workflow.graph.stream(ag.initial(question), stream_mode="updates"):
        for node, change in update.items():
            fields = [k for k in change if k != "steps"]
            print(f"[{node}] 改了 {', '.join(fields) or '（没有）'}：{change['steps'][-1] if 'steps' in change else ''}")
            if node == "generate":
                print(change["answer"])
