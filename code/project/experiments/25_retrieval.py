"""第八章第六节实验：检索的五种做法在评测集上比一比，BM25 和重排要不要留。

五种做法同第八章第四节的 23_stages.py：只用向量、只用 BM25、两路 RRF 融合、融合后重排、只用向量取候选再重排。
只算有依据条文的 42 题；条号直达的题，五种做法都直接取出那一条，和助手的实际流程一样。
最后用配对 bootstrap 看四组差异是不是真的。要先运行过 main.py build-index；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/25_retrieval.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import retrieval as rt  # noqa: E402

METHODS = ["向量", "BM25", "融合", "融合 + 重排", "向量 + 重排"]
PAIRS = [("融合", "融合 + 重排", "重排的作用（融合后）"), ("向量", "向量 + 重排", "重排的作用（只用向量时）"),
         ("向量", "融合", "BM25 的作用（不重排）"), ("向量 + 重排", "融合 + 重排", "BM25 的作用（重排后）")]


def orders(retriever, question, seconds):
    """五种做法各自排出的 id 列表；条号直达的题都用取出的那几条。各做法的用时累加到 seconds。"""
    laws, numbers = rt.parse(question)
    if len(laws) == 1 and numbers:
        return {m: retriever.lookup(laws[0], numbers) for m in METHODS}
    result = {}
    for name, run in (("向量", lambda: [i for i, _ in retriever.search(question, "dense", n=50)]),
                      ("BM25", lambda: [i for i, _ in retriever.search(question, "sparse", n=50)]),
                      ("融合", lambda: [i for i, _ in retriever.hybrid(question)]),
                      ("融合 + 重排", lambda: [i for i, _ in retriever.rerank(question, result["融合"])]),
                      ("向量 + 重排", lambda: [i for i, _ in retriever.rerank(question, result["向量"][:rt.TOP_N])])):
        start = time.perf_counter()
        result[name] = run()
        seconds[name].append(time.perf_counter() - start)
    return result


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    items = [x for x in ev.load_eval_set() if x["evidence"]]
    seconds = {m: [] for m in METHODS}
    ranks = {m: [] for m in METHODS}
    for x in items:
        for m, order in orders(retriever, x["question"], seconds).items():
            ranks[m].append(ev.ranks_of(order, ev.slots(x)))
    metrics = {m: {"Hit@5": [ev.hit_at(r) for r in ranks[m]], "Recall@5": [ev.recall_at(r) for r in ranks[m]],
                   "MRR": [ev.reciprocal_rank(r) for r in ranks[m]]} for m in METHODS}

    print(f"== 1. 五种做法（有依据的 {len(items)} 题；重排的两种只算重排本身的用时）==")
    print(dp.pad("做法", 14) + "".join(dp.pad(k, 10, True) for k in ("Hit@5", "Recall@5", "MRR", "每题用时")))
    for m in METHODS:
        print(dp.pad(m, 14) + "".join(dp.pad(f"{np.mean(v):.3f}", 10, True) for v in metrics[m].values())
              + dp.pad(f"{np.mean(seconds[m]):.2f} 秒", 10, True))

    print("\n== 2. 按题型看 Recall@5 ==")
    print(dp.pad("题型", 12) + dp.pad("题数", 6, True) + "".join(dp.pad(m, 13, True) for m in METHODS))
    for t, idx in ev.by_type(items, range(len(items))).items():
        print(dp.pad(t, 12) + dp.pad(str(len(idx)), 6, True)
              + "".join(dp.pad(f"{np.mean([metrics[m]['Recall@5'][i] for i in idx]):.3f}", 13, True) for m in METHODS))

    print("\n== 3. 差异是真的吗：配对 bootstrap，后者减前者，95% 置信区间 ==")
    for before, after, label in PAIRS:
        print(f"{label}：{before} → {after}")
        for k in ("Recall@5", "MRR"):
            diff, low, high = ev.paired_bootstrap(metrics[before][k], metrics[after][k])
            print(f"  {dp.pad(k, 9)}{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")
