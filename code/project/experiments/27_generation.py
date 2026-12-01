"""第九章第一节实验：查对照表以后，回答有没有变好？

在评测集的 50 题上，主方案和对照表（query.py 的 glossary）各回答一遍，用第八章第六节的规则打分。
主方案的回答和第八章第六节共用缓存 data/project/cache/25_main.json，没有这个文件时重新生成；
对照表的回答缓存在 data/project/cache/27_glossary.json。第一次运行约 4 分钟，主方案也要生成时再加 4 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/27_generation.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import query as qu  # noqa: E402
from modules import retrieval as rt  # noqa: E402

if __name__ == "__main__":
    base = rt.Retriever()
    base.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    records, items = base.records, ev.load_eval_set()
    runs = {"主方案": ev.cached("25_main", items, lambda x: ev.answer_item(base, x)),
            "对照表": ev.cached("27_glossary", items, lambda x: ev.answer_item(qu.QueryRetriever(base, "glossary"), x))}
    scores = {name: [ev.score(x, r, records) for x, r in zip(items, rows)] for name, rows in runs.items()}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    points = sum(len(items[i]["keypoints"]) for i in answerable)
    slots = sum(len(items[i]["evidence"]) for i in answerable)

    print(f"== 1. 规则得分（关键点、引用依据、误拒算有依据的 {len(answerable)} 题，拒答算无答案的 {len(unanswerable)} 题）==")
    print(dp.pad("做法", 10) + "".join(dp.pad(h, w, True) for h, w in (("Recall@5", 10), ("关键点", 8), ("引用依据", 10),
                                                                      ("拒答", 6), ("误拒", 6), ("越界", 6), ("每题用时", 10))))
    for name, rows in runs.items():
        s = scores[name]
        recall = np.mean([ev.recall_at(ev.ranks_of(rows[i]["order"], ev.slots(items[i]))) for i in answerable])
        print(dp.pad(name, 10) + dp.pad(f"{recall:.3f}", 10, True)
              + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{points}", 8, True)
              + dp.pad(f"{sum(s[i]['cited_gold'] for i in answerable)}/{slots}", 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True) + dp.pad(str(sum(x["invalid"] for x in s)), 6, True)
              + dp.pad(f"{np.mean([r['seconds'] for r in rows]):.1f} 秒", 10, True))

    rate = {n: [np.mean(scores[n][i]["hits"]) for i in answerable] for n in runs}
    diff, low, high = ev.paired_bootstrap(rate["主方案"], rate["对照表"])
    print(f"\n== 2. 每题关键点命中率之差（对照表 − 主方案），配对 bootstrap 的 95% 置信区间 ==\n{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")

    print("\n== 3. 回答变了的题：资料里有几条依据、关键点命中几个（主方案 → 对照表）==")
    for i, x in enumerate(items):
        a, b = runs["主方案"][i], runs["对照表"][i]
        if a["answer"] == b["answer"]:
            continue
        found = [sum(any(j in r["used"] for j in slot) for slot in ev.slots(x)) for r in (a, b)]
        hits = [sum(scores[n][i]["hits"]) for n in runs]
        refused = ["拒答" if scores[n][i]["refused"] else "作答" for n in runs]
        line = (f"依据 {found[0]}→{found[1]}/{len(x['evidence'])}，关键点 {hits[0]}→{hits[1]}/{len(x['keypoints'])}"
                if x["evidence"] else f"{refused[0]}→{refused[1]}")
        print(f"[{x['id']}] {x['type']}｜{x['question']}｜{line}")
    same = sum(runs["主方案"][i]["answer"] == runs["对照表"][i]["answer"] for i in range(len(items)))
    print(f"其余 {same} 题的回答一字不差")
    glossary = qu.load_glossary()
    expanded = sum(qu.expand(x["question"], glossary) != x["question"] and not rt.parse(x["question"])[1] for x in items)
    print(f"对照表补了法律用语的题：{expanded} 道；"
          f"生成被截断：{sum(r['completion_tokens'] >= gen.MAX_TOKENS for r in runs['对照表'])} 题")
