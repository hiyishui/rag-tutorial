"""第九章第二节实验：整条检索，交给模型时补上它们所在的章（父块），回答会不会更好？

检索同主方案，取前 5 条；资料先放这 5 条，再按原文顺序补上它们的父块里的其他条文（index_enhancement.py 的 parent_ids：
分章的法规取所在的章，不分章的短法规取整部），总字数到 BUDGET 为止。前 5 条的编号和主方案相同。
资料最长约 5000 个 token，用 Ollama 自己的接口把窗口调到 8192，同第八章第六节的整部法律基线。
主方案的回答和第八章第六节共用缓存 data/project/cache/25_main.json；父块的回答缓存在 data/project/cache/28_parents.json。
第一次运行约 10 分钟。运行（在 code/project/ 目录下）：uv run python experiments/28_parents.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import index_enhancement as ie  # noqa: E402
from modules import retrieval as rt  # noqa: E402

BUDGET = 8000  # 资料的字数上限，主方案是 3000（第八章第五节）
NUM_CTX = 8192


def with_parents(retriever, item, laws):
    """检索前 5 条，补上父块，生成回答。返回一条可以存进缓存的记录，格式同 evaluation.answer_item。"""
    start = time.perf_counter()
    retrieval = retriever.retrieve(item["question"], k=None)
    order = [i for i, _ in retrieval["hits"]]
    if reply := gen.direct_reply(item["question"], retrieval, retriever.records):
        return {"id": item["id"], "order": order, "used": [], "context": "", "answer": reply, "prompt_tokens": 0,
                "completion_tokens": 0, "seconds": time.perf_counter() - start}
    ids = order[:ev.K]
    for i in order[:ev.K]:
        ids += [j for j in ie.parent_ids(retriever.records[i], laws) if j not in ids]
    context, used = gen.build_context([retriever.records[i] for i in ids], budget=BUDGET)
    result = ev.ollama_chat(gen.messages(item["question"], context), num_ctx=NUM_CTX)
    return {"id": item["id"], "order": order, "used": [r["id"] for r in used], "context": context,
            "answer": result["message"]["content"].strip(), "prompt_tokens": result["prompt_eval_count"],
            "completion_tokens": result["eval_count"], "seconds": time.perf_counter() - start}


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    records, items = retriever.records, ev.load_eval_set()
    laws = ie.by_law(records.values())
    runs = {"主方案": ev.cached("25_main", items, lambda x: ev.answer_item(retriever, x)),
            "补上父块": ev.cached("28_parents", items, lambda x: with_parents(retriever, x, laws))}
    scores = {name: [ev.score(x, r, records) for x, r in zip(items, rows)] for name, rows in runs.items()}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    points = sum(len(items[i]["keypoints"]) for i in answerable)
    slots = sum(len(items[i]["evidence"]) for i in answerable)

    print(f"== 1. 规则得分（关键点、引用依据、误拒算有依据的 {len(answerable)} 题，拒答算无答案的 {len(unanswerable)} 题）==")
    print(dp.pad("做法", 10) + "".join(dp.pad(h, w, True) for h, w in (("资料有依据", 12), ("关键点", 8), ("引用依据", 10), ("拒答", 6),
                                                                      ("误拒", 6), ("越界", 6), ("资料", 9), ("每题用时", 10))))
    for name, rows in runs.items():
        s = scores[name]
        found = sum(any(j in rows[i]["used"] for j in slot) for i in answerable for slot in ev.slots(items[i]))
        print(dp.pad(name, 10) + dp.pad(f"{found}/{slots}", 12, True)
              + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{points}", 8, True)
              + dp.pad(f"{sum(s[i]['cited_gold'] for i in answerable)}/{slots}", 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True) + dp.pad(str(sum(x["invalid"] for x in s)), 6, True)
              + dp.pad(f"{np.mean([len(r['context']) for r in rows]):.0f} 字", 9, True)
              + dp.pad(f"{np.mean([r['seconds'] for r in rows]):.1f} 秒", 10, True))

    rate = {n: [np.mean(scores[n][i]["hits"]) for i in answerable] for n in runs}
    diff, low, high = ev.paired_bootstrap(rate["主方案"], rate["补上父块"])
    print(f"\n== 2. 每题关键点命中率之差（补上父块 − 主方案），配对 bootstrap 的 95% 置信区间 ==\n{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")

    print("\n== 3. 关键点命中数变了的题（主方案 → 补上父块）==")
    for i in answerable:
        x, (a, b) = items[i], (sum(scores[n][i]["hits"]) for n in runs)
        if a != b:
            found = [sum(any(j in runs[n][i]["used"] for j in slot) for slot in ev.slots(x)) for n in runs]
            used = runs["补上父块"][i]["used"]
            places = sorted(used.index(j) + 1 for slot in ev.slots(x) for j in slot if j in used)
            print(f"[{x['id']}] {x['type']}｜{x['question']}｜资料里的依据 {found[0]}→{found[1]}/{len(x['evidence'])}，"
                  f"关键点 {a}→{b}/{len(x['keypoints'])}；补上父块后资料 {len(used)} 条，依据排第 {'、'.join(map(str, places))} 条")
    print(f"生成被截断：{sum(r['completion_tokens'] >= gen.MAX_TOKENS for r in runs['补上父块'])} 题")
