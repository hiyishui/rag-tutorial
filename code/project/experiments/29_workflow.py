"""第九章第三节实验：Agentic RAG 工作流比主方案好了多少，代价是什么？

1. 评测集 50 题：主方案（第八章第六节，缓存 25_main.json）和工作流（agent.py 的 Workflow，缓存 29_workflow.json）的规则得分；
2. 每题关键点命中率之差（工作流 − 主方案），配对 bootstrap 的 95% 置信区间；
3. 工作流的每一步做了多少事：用计算工具、顺着引用补条文、补废止它的新规定、判断资料不够再检索、超出字数预算放不进去；
4. 关键点命中数变了的题，列出工作流走过的每一步；
5. 8 道退休题（29_tools.py）：主方案和工作流的回答里，退休年龄、退休时间对不对。
第一次运行约 12 分钟。运行（在 code/project/ 目录下）：uv run python experiments/29_workflow.py
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import agent as ag  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import retrieval as rt  # noqa: E402

retire_items = import_module("29_tools").retire_items  # 同一目录下的 29_tools.py


def table(items, runs, records):
    """打印规则得分，同第九章第二节；另加每题调用模型的次数。返回每种做法每题的得分。"""
    scores = {name: [ev.score(x, r, records) for x, r in zip(items, rows)] for name, rows in runs.items()}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    points = sum(len(items[i]["keypoints"]) for i in answerable)
    slots = sum(len(items[i]["evidence"]) for i in answerable)
    print(dp.pad("做法", 8) + "".join(dp.pad(h, w, True) for h, w in (
        ("资料有依据", 12), ("关键点", 8), ("引用依据", 10), ("拒答", 6), ("误拒", 6), ("越界", 6), ("资料", 9),
        ("调用模型", 10), ("每题用时", 10))))
    for name, rows in runs.items():
        s = scores[name]
        found = sum(any(j in rows[i]["used"] for j in slot) for i in answerable for slot in ev.slots(items[i]))
        print(dp.pad(name, 8) + dp.pad(f"{found}/{slots}", 12, True)
              + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{points}", 8, True)
              + dp.pad(f"{sum(s[i]['cited_gold'] for i in answerable)}/{slots}", 10, True)
              + (dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True) if unanswerable else dp.pad("-", 6, True))
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True) + dp.pad(str(sum(x["invalid"] for x in s)), 6, True)
              + dp.pad(f"{np.mean([len(r['context']) for r in rows]):.0f} 字", 9, True)
              + dp.pad(f"{np.mean([r.get('calls', 1 if r['used'] else 0) for r in rows]):.1f} 次", 10, True)
              + dp.pad(f"{np.mean([r['seconds'] for r in rows]):.1f} 秒", 10, True))
    return scores


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    records, items = retriever.records, ev.load_eval_set()
    workflow = ag.Workflow(retriever)
    runs = {"主方案": ev.cached("25_main", items, lambda x: ev.answer_item(retriever, x)),
            "工作流": ev.cached("29_workflow", items, lambda x: {"id": x["id"]} | workflow.run(x["question"]))}

    print("== 1. 规则得分（关键点、引用依据、误拒算有依据的题，拒答算无答案的题）==")
    scores = table(items, runs, records)
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    print("\n按题型的关键点：" + "；".join(
        f"{t} " + " → ".join(f"{sum(sum(scores[n][i]['hits']) for i in group)}/{sum(len(items[i]['keypoints']) for i in group)}"
                             for n in runs)
        for t, group in ev.by_type(items, range(len(items))).items() if items[group[0]]["evidence"]))
    rate = {n: [np.mean(scores[n][i]["hits"]) for i in answerable] for n in runs}
    diff, low, high = ev.paired_bootstrap(rate["主方案"], rate["工作流"])
    print(f"\n== 2. 每题关键点命中率之差（工作流 − 主方案），配对 bootstrap 的 95% 置信区间 ==\n{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")

    rows = runs["工作流"]
    print(f"\n== 3. 工作流的每一步（{len(rows)} 题）==")
    print(f"用了计算工具：{sum(bool(r['calculation']) for r in rows)} 题（第 {'、'.join(str(x['id']) for x, r in zip(items, rows) if r['calculation'])} 题）")
    print(f"顺着引用补上条文：{sum(bool(r['cited']) for r in rows)} 题，共 {sum(len(r['cited']) for r in rows)} 条")
    print(f"补上废止旧款的新规定：{sum(bool(r['replacing']) for r in rows)} 题（第 "
          f"{'、'.join(str(x['id']) for x, r in zip(items, rows) if r['replacing'])} 题）")
    print(f"判断资料不够、补充检索：{sum(r['searches'] > 1 for r in rows)} 题（第 "
          f"{'、'.join(str(x['id']) for x, r in zip(items, rows) if r['searches'] > 1)} 题）")
    print(f"有条文超出 3000 字的预算、没放进资料：{sum(len(r['ids']) > len(r['used']) for r in rows if r['context'])} 题")

    print("\n== 4. 关键点命中数变了的题（主方案 → 工作流）==")
    for i in answerable:
        x, (a, b) = items[i], (sum(scores[n][i]["hits"]) for n in runs)
        if a != b:
            print(f"[{x['id']}] {x['type']}｜{x['question']}｜关键点 {a}→{b}/{len(x['keypoints'])}")
            for step in rows[i]["steps"]:
                print(f"    {step[:150]}")

    retire = retire_items()
    print(f"\n== 5. {len(retire)} 道退休题：回答里的退休年龄、退休时间对不对 ==")
    retire_runs = {"主方案": ev.cached("29_retire_main", retire, lambda x: ev.answer_item(retriever, x)),
                   "工作流": ev.cached("29_retire_workflow", retire, lambda x: {"id": x["id"]} | workflow.run(x["question"]))}
    for name, rs in retire_runs.items():
        hits = [ev.score(x, r, records)["hits"] for x, r in zip(retire, rs)]
        print(f"{dp.pad(name, 8)}关键点 {sum(map(sum, hits))}/{sum(map(len, hits))}｜全对的题 {sum(all(h) for h in hits)}/{len(retire)}")
    print("主方案回答的结尾：")
    for x, r in zip(retire, retire_runs["主方案"]):
        print(f"  [{x['id']}] 应为 {'、'.join(k.split('|')[0] for k in x['keypoints'])}｜……{r['answer'].replace(chr(10), '')[-90:]}")
