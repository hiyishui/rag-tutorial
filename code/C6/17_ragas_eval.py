"""第六章第二节示例：用 RAGAS 的 @experiment 在评测集上批量评估 RAG 回答，并和第一节自己写的指标对照。

对有依据条文的 37 题（RAG 回答取第一节缓存的 data/C6/cache/answers.json），每题算三个 RAGAS 指标：
忠实度 Faithfulness；上下文召回 ContextRecall；事实正确性 FactualCorrectness 的召回模式（参考答案里的说法，回答覆盖了几成）。
结果由 RAGAS 存成 CSV：data/C6/cache/ragas/experiments/rag_baseline.csv。
第一次运行本机约 10 分钟；评判模型的回答有缓存，再次运行几秒钟就完。
运行（在项目根目录）：uv run python code/C6/17_ragas_eval.py
"""

import asyncio
import time
from importlib import import_module

import numpy as np
from ragas import Dataset, experiment
from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness
from ragas.metrics.collections.context_recall.util import ContextRecallInput, ContextRecallOutput
from ragas.metrics.collections.factual_correctness.util import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
    NLIStatementInput,
    NLIStatementOutput,
)

setup = import_module("17_ragas_setup")
ge = import_module("16_generation_eval")
es, pad = setup.es, setup.es.pad
ROOT_DIR = es.ROOT / "data" / "C6" / "cache" / "ragas"
LLM = setup.evaluator()
FAITHFULNESS = Faithfulness(llm=LLM)
CONTEXT_RECALL = ContextRecall(llm=LLM)
FACTUAL_RECALL = FactualCorrectness(llm=LLM, mode="recall")
LIMIT = asyncio.Semaphore(4)  # 同时最多评 4 题：本机模型一次只能处理一两个请求，提交太多只会排队


@experiment()
async def rag_baseline(row):
    """评一题：row 是数据集里的一行，返回这一行加上三个指标的得分。"""
    contexts = setup.split_context(row["context"])
    async with LIMIT:
        f = await FAITHFULNESS.ascore(user_input=row["question"], response=row["response"], retrieved_contexts=contexts)
        r = await CONTEXT_RECALL.ascore(user_input=row["question"], retrieved_contexts=contexts, reference=row["reference"])
        c = await FACTUAL_RECALL.ascore(response=row["response"], reference=row["reference"])
    return {**row, "faithfulness": f.value, "context_recall": r.value, "factual_recall": c.value}


async def recall_steps(question, contexts, reference):
    """上下文召回的中间结果：参考答案拆成的每句话，以及它能否归到资料上（attributed 为 1 或 0）。"""
    out = await LLM.agenerate(CONTEXT_RECALL.prompt.to_string(
        ContextRecallInput(question=question, context="\n".join(contexts), answer=reference)), ContextRecallOutput)
    return out.classifications


async def claim_steps(text, against):
    """事实正确性的一个方向：把 text 拆成说法，再逐条判断能否从 against 推出。"""
    claims = await LLM.agenerate(FACTUAL_RECALL.prompt.to_string(ClaimDecompositionInput(
        response=text, atomicity=FACTUAL_RECALL.atomicity, coverage=FACTUAL_RECALL.coverage)), ClaimDecompositionOutput)
    out = await LLM.agenerate(FACTUAL_RECALL.nli_prompt.to_string(
        NLIStatementInput(context=against, statements=claims.claims)), NLIStatementOutput)
    return out.statements


async def explain(items, records):
    """拆开看两道题：第 30 题的上下文召回，第 36 题的事实召回。和 ascore 用同样的提示词，直接读缓存。"""
    x, r = items[30], records[30]
    contexts = setup.split_context(r["context"])
    print(f"\n== 4. 拆开看第 30 题的上下文召回 ==\n资料：{'、'.join(setup.name_of(c) for c in contexts)}")
    for c in await recall_steps(x["question"], contexts, x["reference"]):
        print(f"{c.attributed}  {c.statement}\n   理由：{c.reason}")
    x, r = items[36], records[36]
    print("\n== 5. 拆开看第 36 题的事实召回 ==")
    tp = await claim_steps(r["rag"], x["reference"])
    print(f"【回答拆成说法，逐条对照参考答案】TP（能推出）{sum(s.verdict for s in tp)} 条，FP {sum(1 - s.verdict for s in tp)} 条")
    for s in tp:
        print(f"{s.verdict}  {s.statement}")
    fn = await claim_steps(x["reference"], r["rag"])
    print(f"【参考答案拆成说法，逐条对照回答】FN（推不出）{sum(1 - s.verdict for s in fn)} 条")
    for s in fn:
        print(f"{s.verdict}  {s.statement}")


def build_dataset(items, records):
    """把评测集和第一节的 RAG 回答整理成 RAGAS 的 Dataset，一题一行，存成 CSV。"""
    dataset = Dataset(name="eval_set", backend="local/csv", root_dir=str(ROOT_DIR))
    for x in items:
        r = records[x["id"]]
        dataset.append({"id": x["id"], "type": x["type"], "question": x["question"], "context": r["context"],
                        "response": r["rag"], "reference": x["reference"]})
    dataset.save()
    return dataset


if __name__ == "__main__":
    all_items = es.load_eval_set()
    items = [x for x in all_items if x["evidence"]]
    records = {r["id"]: r for r in ge.load_answers(all_items)}
    start = time.perf_counter()
    results = asyncio.run(rag_baseline.arun(build_dataset(items, records), name="rag_baseline"))
    print(f"（{len(results)} 题，用时 {time.perf_counter() - start:.0f} s）")
    ragas = {int(row["id"]): row for row in results}  # 结果按完成的先后排列，按题号取

    ours = {}
    for x in items:
        r = records[x["id"]]
        ours[x["id"]] = (sum(e in r["docs"] for e in x["evidence"]) / len(x["evidence"]),  # 第一节的 Recall@3
                         np.mean(ge.judge_rules(x, r)["rag_hits"]))  # 第一节的关键点命中比例
    print("\n== 1. RAGAS 的三个指标和第一节的指标（按题型取平均）==")
    print(f"{pad('题型', 16)}题数    忠实度  上下文召回  Recall@3  事实召回  关键点")
    rows = [(ragas[x["id"]]["faithfulness"], ragas[x["id"]]["context_recall"], ours[x["id"]][0],
             ragas[x["id"]]["factual_recall"], ours[x["id"]][1]) for x in items]
    for t, group in (es.by_type(items, rows) | {"全部": rows}).items():
        arr = np.array(group, dtype=float)
        print(f"{pad(t, 16)}{len(group):>4}{np.nanmean(arr[:, 0]):>10.3f}{np.nanmean(arr[:, 1]):>12.3f}"
              f"{arr[:, 2].mean():>10.3f}{np.nanmean(arr[:, 3]):>10.3f}{arr[:, 4].mean():>8.3f}")

    print("\n== 2. 上下文召回和 Recall@3 不一致的题 ==")
    for x in items:
        if abs(ragas[x["id"]]["context_recall"] - ours[x["id"]][0]) > 1e-9:
            print(f"第 {x['id']} 题 {x['question']}：上下文召回 {ragas[x['id']]['context_recall']:.2f}，Recall@3 {ours[x['id']][0]:.2f}")

    print("\n== 3. 事实召回和关键点相差 0.5 以上的题 ==")
    for x in items:
        if abs(ragas[x["id"]]["factual_recall"] - ours[x["id"]][1]) >= 0.5:
            print(f"第 {x['id']} 题 {x['question']}：事实召回 {ragas[x['id']]['factual_recall']:.2f}，关键点 {ours[x['id']][1]:.2f}")

    asyncio.run(explain({x["id"]: x for x in items}, records))
