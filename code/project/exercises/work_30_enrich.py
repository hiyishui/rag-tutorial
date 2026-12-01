"""第九章第四节练习 2 参考答案：重排时，让重排模型也看到引用关系。

重排模型一次只看“问题 + 一条”，第四十六条“依照本法第四十一条第一款规定解除劳动合同的”讲的是裁员，它看不出来。
这里重排时，在每条候选的检索文字后面接上它引用的条文，每条只取正文的前 60 个字，比如第四十六条后面接上
“第四十一条：有下列情形之一，需要裁减人员二十人以上……”。索引不变，只改重排读到的文字。
两套题上比较三种做法的前 5 名：原来的重排；接上引用的条文再重排；再把前 5 条在图上的邻居放进候选，一起重排。
列出第三种做法里依据的名次变了的题。要先运行过 main.py build-index。约 3 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_30_enrich.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import graph as gr  # noqa: E402
from modules import index_construction as ic  # noqa: E402
from modules import retrieval as rt  # noqa: E402

HEAD = 60  # 被引用的条文取正文的前 60 个字，大致是第一句话；全文接上，会超出重排模型一次能读的 512 个 token


def plain(question):
    return re.sub(r"[\s，。？！、“”\"]", "", question)


def enriched(record, records, links):
    """检索文字（出处 + 原文），后面接上它引用的条文的开头。"""
    cited = gr.linked(links, record["id"], "引用", False)
    # 原文以“第X条”加一个全角空格开头，在全角空格处切开，后半段就是正文
    lines = [f"{records[j]['label']}：{records[j]['text'].split(chr(0x3000), 1)[-1][:HEAD]}" for j in cited]
    return ic.search_text(record) + ("\n引用的条文：\n" + "\n".join(lines) if lines else "")


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 加载重排模型
    records = retriever.records
    links = gr.build(records)
    print("劳动合同法第四十六条接上的部分：" + enriched(records["劳动合同法第四十六条"], records, links).split("引用的条文：")[1] + "\n")
    project = [x for x in ev.load_eval_set() if x["evidence"]]
    seen = {plain(x["question"]) for x in ev.load_eval_set()}
    chapter6 = [x for x in json.loads((config.ROOT / "data" / "C6" / "eval_set.json").read_text(encoding="utf-8"))
                if x["evidence"] and plain(x["question"]) not in seen]
    for name, items in (("本项目的评测集", project), ("第六章的评测集", chapter6)):
        ranks = {"原来的重排": [], "接上引用的条文再重排": [], "再把图上的邻居放进候选": []}
        for x in items:
            retrieval = retriever.retrieve(x["question"], k=None)
            order = [i for i, _ in retrieval["hits"]]
            enriched_order = pooled = order  # 条号直达的题不重排
            if retrieval["route"] != "条号直达":
                # predict 给每一对（问题，文字）打一个分，越高越相关；分数取负再从小到大排，就是从高到低
                rerank = lambda ids: [i for _, i in sorted(zip(  # noqa: E731
                    -retriever.reranker.predict([(x["question"], enriched(records[i], records, links)) for i in ids]), ids))]
                enriched_order = rerank(order)
                pooled = rerank(order + [j for j in gr.neighbors(links, enriched_order[:ev.K]) if j not in order])
            for label, o in zip(ranks, (order, enriched_order, pooled)):
                ranks[label].append(ev.ranks_of(o, ev.slots(x)))
        print(f"== {name}（{len(items)} 题）：Recall@5 / MRR ==")
        for label, rk in ranks.items():
            print(f"{label}：{np.mean([ev.recall_at(r) for r in rk]):.3f} / {np.mean([ev.reciprocal_rank(r) for r in rk]):.3f}")
        show = lambda rk: "/".join(str(r) if r else "-" for r in rk)  # noqa: E731
        print("  依据的名次变了的题（原来的重排 → 再把图上的邻居放进候选）：")
        for x, a, b in zip(items, ranks["原来的重排"], ranks["再把图上的邻居放进候选"]):
            if a != b:
                print(f"  [{x['id']}] {x['question']}：{show(a)} → {show(b)}")
