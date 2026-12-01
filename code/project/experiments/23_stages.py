"""第八章第四节实验：检索的每一步各起了多大作用？

五种做法：只用向量、只用 BM25、两路 RRF 融合、融合后重排、只用向量取候选再重排。两组问题：
  典型请求：5 个典型请求的 12 条依据，前 5 条、前 10 条里各有几条；
  点名和口语：experiments/23_law_filter.py 的 40 个问题，排第一的是不是标准答案。
最后列出每条依据在各阶段排第几，以及每一步的用时。要先运行过 main.py build-index。第一次重排要加载模型，约半分钟。
运行（在 code/project/ 目录下）：uv run python experiments/23_stages.py
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import retrieval as rt  # noqa: E402


def ranked(retriever, question, seconds):
    """五种做法各自排出的 id 列表（重排的两种是对 20 条候选的完整排序）；各步用时累加到 seconds。"""
    steps = {}
    for name, run in (("向量", lambda: [i for i, _ in retriever.search(question, "dense", n=50)]),
                      ("BM25", lambda: [i for i, _ in retriever.search(question, "sparse", n=50)]),
                      ("融合", lambda: [i for i, _ in retriever.hybrid(question)]),
                      ("融合 + 重排", lambda: [i for i, _ in retriever.rerank(question, steps["融合"])]),
                      ("向量 + 重排", lambda: [i for i, _ in retriever.rerank(question, steps["向量"][:rt.TOP_N])])):
        start = time.perf_counter()
        steps[name] = run()
        seconds.setdefault(name, []).append(time.perf_counter() - start)
    return steps


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    seconds = {}
    requests = [(x["id"], x["question"], [rt.ref_id(ref) for ref in x["basis"]])
                for x in json.loads(config.TYPICAL.read_text(encoding="utf-8"))]
    typical = [(x, ranked(retriever, x[1], seconds)) for x in requests]
    spec = importlib.util.spec_from_file_location("law_filter", Path(__file__).with_name("23_law_filter.py"))
    law_filter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(law_filter)
    questions = law_filter.named_questions(list(retriever.records.values())) + law_filter.COLLOQUIAL
    named = [(gold, ranked(retriever, q, seconds)) for q, gold in questions]

    total = sum(len(gold) for (_, _, gold), _ in typical)
    print(f"== 1. 典型请求的 {total} 条依据进了前 5、前 10 名的条数；{len(questions)} 个点名和口语问题排第一的题数 ==")
    print(dp.pad("做法", 14) + dp.pad("前 5", 8, True) + dp.pad("前 10", 8, True) + dp.pad("排第一", 10, True))
    for name in seconds:
        top5, top10 = (sum(g in steps[name][:k] for (_, _, gold), steps in typical for g in gold) for k in (5, 10))
        first = sum(steps[name][0] == gold for gold, steps in named)
        print(dp.pad(name, 14) + dp.pad(f"{top5}/{total}", 8, True) + dp.pad(f"{top10}/{total}", 8, True)
              + dp.pad(f"{first}/{len(questions)}", 10, True))

    print("\n== 2. 典型请求的每条依据在各阶段排第几（向量、BM25 各看前 50 名，融合和重排只有 20 条候选；- 表示不在其中）==")
    for (number, question, gold), steps in typical:
        print(f"请求 {number}：{question}")
        for g in gold:
            print(f"  {dp.pad(g, 28)}" + "，".join(f"{name} {steps[name].index(g) + 1 if g in steps[name] else '-'}"
                                                 for name in ("向量", "BM25", "融合", "融合 + 重排")))

    print(f"\n== 3. 每一步平均用时（{len(questions) + len(requests)} 个问题；重排两栏只算重排本身）==")
    print("".join(dp.pad(name, 14, True) for name in seconds))
    print("".join(dp.pad(f"{sum(s) / len(s):.2f} 秒", 14, True) for s in seconds.values()))
