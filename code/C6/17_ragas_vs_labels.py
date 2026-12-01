"""第六章第二节示例：RAGAS 的忠实度靠得住吗？拿第一节作者标注的 82 个回答检验。

对 data/C6/faithfulness_labels.json 里的每个回答算 RAGAS 忠实度（0 到 1）。得分为 1，即每条说法都能从资料推出，
记为“有依据”，否则记为“无依据”，再用第一节 16_llm_judge.py 的 confusion 和作者标注对照。
第一次运行本机约 10 分钟；有缓存时几秒钟。
运行（在项目根目录）：uv run python code/C6/17_ragas_vs_labels.py
"""

import asyncio
import math
import time
from importlib import import_module

from ragas.metrics.collections import Faithfulness

setup = import_module("17_ragas_setup")
judge = import_module("16_llm_judge")
LIMIT = asyncio.Semaphore(4)


async def score_all(metric, rows):
    """给每个回答算忠实度，返回得分列表（和 rows 一一对应）。"""
    async def one(q, answer):
        async with LIMIT:
            result = await metric.ascore(user_input=q["question"], response=answer,
                                         retrieved_contexts=setup.split_context(q["context"]))
            return result.value
    return await asyncio.gather(*(one(q, a["answer"]) for q, a in rows))


def verdict(score, threshold=1.0):
    """得分不低于阈值算有依据。拆不出说法时得分是 NaN：回答里没有可核对的内容，也算有依据。"""
    return "有依据" if math.isnan(score) or score >= threshold else "无依据"


async def main():
    metric = Faithfulness(llm=setup.evaluator())
    rows = [(q, a) for q in setup.load_labels() for a in q["answers"]]
    start = time.perf_counter()
    scores = await score_all(metric, rows)
    print(f"== 1. 得分分布（{len(rows)} 个回答，用时 {time.perf_counter() - start:.0f} s）==")
    for source in ["RAG", "闭卷"]:
        s = [x for (_, a), x in zip(rows, scores) if a["source"] == source]
        print(f"{source}：得 1 分 {sum(x == 1 for x in s)} 个，0 到 1 之间 {sum(0 < x < 1 for x in s)} 个，"
              f"0 分 {sum(x == 0 for x in s)} 个，拆不出说法（NaN）{sum(math.isnan(x) for x in s)} 个")

    print("\n== 2. 和作者标注对照（得分为 1 记为有依据，不含拿不准的回答）==")
    judge.confusion([(a["label"], verdict(x)) for (_, a), x in zip(rows, scores)])

    print("\n== 3. 两种回答里有依据的比例（不含拿不准的回答）==")
    for source in ["RAG", "闭卷"]:
        pairs = [(a["label"], verdict(x)) for (_, a), x in zip(rows, scores) if a["source"] == source and a["label"] != "拿不准"]
        print(f"{source}：作者标注 {sum(a == '有依据' for a, _ in pairs)}/{len(pairs)}，RAGAS {sum(v == '有依据' for _, v in pairs)}/{len(pairs)}")

    print("\n== 4. 作者标为有依据、RAGAS 却给不到 1 分的 RAG 回答：被判为不能推出的说法 ==")
    for (q, a), x in zip(rows, scores):
        if a["source"] == "RAG" and a["label"] == "有依据" and verdict(x) == "无依据":
            _, verdicts = await setup.steps(metric, q["question"], a["answer"], setup.split_context(q["context"]))
            print(f"第 {q['id']} 题（{x:.2f}）：" + "；".join(v.statement for v in verdicts if v.verdict == 0))


if __name__ == "__main__":
    asyncio.run(main())
