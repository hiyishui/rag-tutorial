"""第七章第一节示例：在第六章的 41 道题上比较四种做法——固定流程、智能体、打开思考的智能体、工作流。

固定流程就是第五章的链路：检索一次，生成一次。指标沿用第六章第一节的规则：关键点、无依据的题有没有拒答；
另加一项“资料外的数字”：回答里带单位的数字（如 150%、90 天），在检索到的资料里找不到，多半是模型凭记忆写的。
结果缓存在 data/C7/cache/compare.json（目录不存在时自动创建），再次运行时直接读取。第一次运行本机约 18 分钟，其中打开思考的智能体约 12 分钟。
运行（在项目根目录）：uv run python code/C7/18_compare.py
"""

import json
import re
import time
from importlib import import_module

import numpy as np

ar = import_module("18_agentic_rag")
wf = import_module("18_workflow")
gen, es, retriever, names = ar.gen, ar.es, ar.retriever, ar.names
metrics, pad = es.metrics, es.pad
CACHE = es.ROOT / "data" / "C7" / "cache" / "compare.json"
QUANTITY = re.compile(r"(\d+)(?:%|个?(?:天|日|月|年|小时|倍|岁|周))")


def fixed(question):
    """固定流程：检索一次，生成一次。"""
    start = time.perf_counter()
    docs, _ = retriever(question)
    answer, _ = gen.generate(question, gen.build_context([retriever.texts[i] for i in docs]))
    return {"answer": gen.render(answer, [names[i] for i in docs]), "sources": [retriever.texts[i] for i in docs],
            "searches": 1, "llm_calls": 1, "seconds": time.perf_counter() - start}


def by_agent(agent):
    """智能体：检索次数是 search_laws 和 get_article 的调用次数之和，资料是所有工具返回的文字。"""
    def answer(question):
        reply, messages, seconds = ar.run(question, agent)
        return {"answer": reply, "sources": [m.content for m in messages if m.type == "tool"],
                "tools": [name for name, _ in ar.tool_calls(messages)], "searches": len(ar.tool_calls(messages)),
                "llm_calls": sum(m.type == "ai" for m in messages), "seconds": seconds}
    return answer


def by_workflow(question):
    """工作流：检索次数是 retrieve 节点执行的次数，模型调用是判断次数加 1 次生成。"""
    reply, state, seconds = wf.run(question)
    checks = sum(s.startswith("判断") for s in state["steps"])
    return {"answer": reply, "sources": [retriever.texts[i] for i in state["docs"]],
            "searches": state["searches"], "llm_calls": checks + 1, "seconds": seconds}


def load_results(items):
    """四种做法各回答 41 题；有缓存就直接读取。"""
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    systems = {"固定流程": fixed, "智能体": by_agent(ar.agent), "智能体（打开思考）": by_agent(ar.thinking_agent()),
               "工作流": by_workflow}
    results = {label: [run(x["question"]) for x in items] for label, run in systems.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def outside_numbers(record):
    """回答里带单位的数字，在检索到的资料里找不到的（先用第六章第一节的 normalize 统一写法）。"""
    found = {int(n) for n in QUANTITY.findall(metrics.normalize(record["answer"]))}
    return sorted(found - {int(n) for n in QUANTITY.findall(metrics.normalize("".join(record["sources"])))})


if __name__ == "__main__":
    items = es.load_eval_set()
    results = load_results(items)

    print("== 1. 41 题汇总（关键点只算有依据条文的 37 题，共 52 个）==")
    print(f"{pad('做法', 20)}关键点  无依据拒答  资料外的数字  平均检索  平均调用模型  平均用时")
    for label, records in results.items():
        hits = sum(sum(metrics.keypoint_hits(r["answer"], x["keypoints"])) for x, r in zip(items, records) if x["evidence"])
        refused = sum(gen.REFUSAL in r["answer"] for x, r in zip(items, records) if x["type"] == "无依据")
        outside = sum(bool(outside_numbers(r)) for r in records)
        print(f"{pad(label, 20)}{hits:>3}/52{refused:>9}/4{outside:>10} 题"
              f"{np.mean([r['searches'] for r in records]):>10.2f}{np.mean([r['llm_calls'] for r in records]):>12.2f}"
              f"{np.mean([r['seconds'] for r in records]):>10.1f} s")

    print("\n== 2. 多条综合 6 题的关键点（每题命中数/关键点数）==")
    multi = [(x, i) for i, x in enumerate(items) if x["type"] == "多条综合"]
    print(f"{pad('做法', 20)}" + "".join(f"{'第 ' + str(x['id']) + ' 题':>9}" for x, _ in multi))
    for label, records in results.items():
        cells = [f"{sum(metrics.keypoint_hits(records[i]['answer'], x['keypoints']))}/{len(x['keypoints'])}" for x, i in multi]
        print(f"{pad(label, 20)}" + "".join(f"{c:>11}" for c in cells))

    print("\n== 3. 回答里有资料外的数字的题 ==")
    for label, records in results.items():
        cases = [f"第 {x['id']} 题 {outside_numbers(r)}" for x, r in zip(items, records) if outside_numbers(r)]
        print(f"{label}：{'；'.join(cases) or '无'}")

    print("\n== 4. 智能体的工具调用：不是“只调用一次 search_laws”的题 ==")
    for label in ["智能体", "智能体（打开思考）"]:
        cases = [f"第 {x['id']} 题 {r['tools']}" for x, r in zip(items, results[label]) if r["tools"] != ["search_laws"]]
        calls = sum(r["tools"].count("get_article") for r in results[label])
        print(f"{label}：{'；'.join(cases) or '无'}。get_article 一共被调用 {calls} 次")
    print("工作流检索了 2 次的题：" + "、".join(f"第 {x['id']} 题" for x, r in zip(items, results["工作流"]) if r["searches"] == 2))
