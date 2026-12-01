"""第九章第二节练习 2 参考答案：子块要不要带上出处和所属的款？

两种子块，检索流程同实验 28_index.py 的“子块检索”（取 60 个子块，换成所在的条，留前 20 条，用整条重排）：
  带上下文：index_enhancement.children 的切法，每个子块第一行是出处，项前面接上所属的款；
  只有这一行：第四章第五节的切法，每一款、每一项就是它自己那一行。
在本项目评测集有依据的 42 题上比较，并看第四十六条第（四）项这个子块在两种切法下的样子。
带上下文的索引沿用实验 28_index.py 建好的 data/project/cache/28_children.db，要先运行那个实验；另建的索引在 28_raw_children.db。约 2 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_28_raw_children.py
"""

import sys
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from importlib import import_module  # noqa: E402

import config  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import index_construction as ic  # noqa: E402
from modules import index_enhancement as ie  # noqa: E402
from modules import retrieval as rt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
Children = import_module("28_index").Children  # 子块检索，同实验 28_index.py


def raw_children(record):
    """每一款、每一项就是它自己那一行，不带出处，也不接所属的款。"""
    lines = filter(None, (x.strip() for x in record["text"].split("\n")))
    return [(f"{record['id']}#{n}", line) for n, line in enumerate(lines, 1)]


if __name__ == "__main__":
    base = rt.Retriever()
    base.rerank("预热", ["劳动法第一条"])
    records = list(base.records.values())
    target = base.records["劳动合同法第四十六条"]
    print("== 1. 第四十六条第（四）项这个子块 ==")
    print(f"带上下文：\n{ie.children(target)[4][1]}\n只有这一行：\n{raw_children(target)[4][1]}")

    built = MilvusClient(str(config.CACHE / "28_children.db"))
    built.load_collection(ic.COLLECTION)
    methods = {"带上下文": Children(built),
               "只有这一行": Children(ie.build_index(config.CACHE / "28_raw_children.db",
                                                   [(i, text, r) for r in records for i, text in raw_children(r)]))}
    items = [x for x in ev.load_eval_set() if x["evidence"]]
    print(f"\n== 2. 本项目评测集（{len(items)} 题）：Recall@20 / Recall@5 / MRR ==")
    for name, retriever in methods.items():
        retriever.reranker = base.reranker
        ranks = [ev.ranks_of([i for i, _ in retriever.retrieve(x["question"], k=None)["hits"]], ev.slots(x)) for x in items]
        print(f"{name}：{np.mean([ev.recall_at(r, 20) for r in ranks]):.3f} / {np.mean([ev.recall_at(r) for r in ranks]):.3f} / "
              f"{np.mean([ev.reciprocal_rank(r) for r in ranks]):.3f}")
