"""第九章第四节实验：引用与废止关系图能帮检索找回漏掉的依据吗？

1. 图的概况：节点、边，跨法规的引用；
2. 依据离检索结果有多远：主方案前 5 条漏掉的依据，是不是前 5 条在图上走一步就能到（正向：它们引用的、废止它们的；
   反向：引用它们的），或者在重排前的前 20 名候选里；
3. 图的两种用法：把前 5 条的邻居放进重排的候选、和原来的候选一起重排，前 5 名有没有变（条号直达的题没有重排分数，不放）；
   或者把邻居直接接在前 5 条后面，依据多找回几条、平均多带进几条；
4. 评测集 50 题的回答：主方案（缓存 25_main.json），接上正向的邻居（同第三节的补全，缓存 30_forward.json），
   接上正反向的邻居（缓存 30_both.json）。
第一次运行约 10 分钟。运行（在 code/project/ 目录下）：uv run python experiments/30_graph.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import graph as gr  # noqa: E402
from modules import retrieval as rt  # noqa: E402


def plain(question):
    return re.sub(r"[\s，。？！、“”\"]", "", question)


def found(ids, item):
    """ids 覆盖了这一题的几条依据。"""
    return sum(any(j in ids for j in slot) for slot in ev.slots(item))


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    records = retriever.records
    links = gr.build(records)
    print("== 1. 图的概况 ==")
    print("\n".join(gr.summary(links)))
    cross = Counter((records[a]["short"], records[b]["short"]) for a, b, k in links.edges(keys=True)
                    if k == "引用" and records[a]["short"] != records[b]["short"])
    print(f"跨法规的引用 {sum(cross.values())} 条：" + "；".join(f"{a} → {b} {n} 条" for (a, b), n in cross.most_common()))

    project = [x for x in ev.load_eval_set() if x["evidence"]]
    seen = {plain(x["question"]) for x in ev.load_eval_set()}
    chapter6 = [x for x in json.loads((config.ROOT / "data" / "C6" / "eval_set.json").read_text(encoding="utf-8"))
                if x["evidence"] and plain(x["question"]) not in seen]
    print("\n== 2. 主方案前 5 条漏掉的依据在哪里 ==")
    rows = {}
    for name, items in (("本项目的评测集", project), ("第六章的评测集", chapter6)):
        where, rows[name] = Counter(), []
        for x in items:
            retrieval = retriever.retrieve(x["question"], k=None)  # 同 evaluation.answer_item，条号直达的题直接取出那一条
            hits = retrieval["hits"]
            top5 = [i for i, _ in hits[:ev.K]]
            forward, both = gr.neighbors(links, top5, reverse=False), gr.neighbors(links, top5)
            rows[name].append({"item": x, "hits": hits, "top5": top5, "正向": forward, "正反向": both,
                               "direct": retrieval["route"] == "条号直达"})
            for slot in ev.slots(x):
                if any(j in top5 for j in slot):
                    where["在前 5 条里"] += 1
                    continue
                place = ("正向走一步" if any(j in forward for j in slot) else "反向走一步" if any(j in both for j in slot)
                         else "前 20 名候选里" if any(j in [i for i, _ in hits] for j in slot) else "都不在")
                where[place] += 1
                print(f"  {name}[{x['id']}] {x['question']}｜漏掉 {'或'.join(slot)}｜{place}")
        print(f"{name}（{len(items)} 题，{sum(where.values())} 条依据）："
              + "，".join(f"{k} {where[k]}" for k in ("在前 5 条里", "正向走一步", "反向走一步", "前 20 名候选里", "都不在")))

    print("\n== 3. 图的两种用法：放进重排的候选 / 直接接在前 5 条后面 ==")
    print(dp.pad("题集", 16) + dp.pad("做法", 22) + "".join(dp.pad(h, w, True) for h, w in (
        ("前 5 名的依据", 14), ("MRR", 8), ("资料里的依据", 14), ("平均多带进", 12))))
    for name, data in rows.items():
        slots = sum(len(d["item"]["evidence"]) for d in data)
        base = [ev.ranks_of([i for i, _ in d["hits"]], ev.slots(d["item"])) for d in data]
        pooled = []
        for d in data:  # 邻居也让重排模型打分，和原来的候选按分数一起排
            candidates = [i for i, _ in d["hits"]]
            extra = [j for j in d["正反向"] if j not in candidates]
            merged = d["hits"] if d["direct"] else sorted(d["hits"] + retriever.rerank(d["item"]["question"], extra),
                                                          key=lambda h: -h[1])
            pooled.append(ev.ranks_of([i for i, _ in merged], ev.slots(d["item"])))
        for label, ranks in (("主方案", base), ("邻居放进重排的候选", pooled)):
            print(dp.pad(name, 16) + dp.pad(label, 22) + dp.pad(f"{sum(r <= ev.K for rk in ranks for r in rk if r)}/{slots}", 14, True)
                  + dp.pad(f"{np.mean([ev.reciprocal_rank(r) for r in ranks]):.3f}", 8, True) + dp.pad("-", 14, True) + dp.pad("-", 12, True))
        for way in ("正向", "正反向"):  # 不打分，邻居全部接在前 5 条后面
            print(dp.pad(name, 16) + dp.pad(f"接上{way}的邻居", 22) + dp.pad("-", 14, True) + dp.pad("-", 8, True)
                  + dp.pad(f"{sum(found(d['top5'] + d[way], d['item']) for d in data)}/{slots}", 14, True)
                  + dp.pad(f"{np.mean([len(d[way]) for d in data]):.1f} 条", 12, True))
        for x, a, b in zip([d["item"] for d in data], base, pooled):
            if a != b:
                show = lambda rk: "/".join(str(r) if r else "-" for r in rk)  # noqa: E731
                print(f"  放进候选后依据的名次变了：[{x['id']}] {x['question']}｜{show(a)} → {show(b)}")

    items = ev.load_eval_set()
    runs = {"主方案": ev.cached("25_main", items, lambda x: ev.answer_item(retriever, x)),
            "接上正向": ev.cached("30_forward", items, lambda x: ev.answer_item(
                retriever, x, expand=lambda ids: gr.neighbors(links, ids, reverse=False))),
            "接上正反向": ev.cached("30_both", items, lambda x: ev.answer_item(
                retriever, x, expand=lambda ids: gr.neighbors(links, ids)))}
    scores = {n: [ev.score(x, r, records) for x, r in zip(items, rs)] for n, rs in runs.items()}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    points = sum(len(items[i]["keypoints"]) for i in answerable)
    slots = sum(len(items[i]["evidence"]) for i in answerable)
    print(f"\n== 4. 评测集 {len(items)} 题的回答 ==")
    print(dp.pad("做法", 12) + "".join(dp.pad(h, w, True) for h, w in (
        ("资料有依据", 12), ("关键点", 8), ("引用依据", 10), ("拒答", 6), ("误拒", 6), ("资料", 9), ("每题用时", 10))))
    for n, rs in runs.items():
        s = scores[n]
        print(dp.pad(n, 12) + dp.pad(f"{sum(found(rs[i]['used'], items[i]) for i in answerable)}/{slots}", 12, True)
              + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{points}", 8, True)
              + dp.pad(f"{sum(s[i]['cited_gold'] for i in answerable)}/{slots}", 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True)
              + dp.pad(f"{np.mean([len(r['context']) for r in rs]):.0f} 字", 9, True)
              + dp.pad(f"{np.mean([r['seconds'] for r in rs]):.1f} 秒", 10, True))
    rate = {n: [np.mean(scores[n][i]["hits"]) for i in answerable] for n in runs}
    for a, b in (("主方案", "接上正向"), ("主方案", "接上正反向"), ("接上正向", "接上正反向")):
        diff, low, high = ev.paired_bootstrap(rate[a], rate[b])
        print(f"关键点命中率之差（{b} − {a}）：{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")
    print("关键点命中数变了的题（主方案 / 接上正向 / 接上正反向）：")
    for i in answerable:
        counts = [sum(scores[n][i]["hits"]) for n in runs]
        if len(set(counts)) > 1:
            x = items[i]
            print(f"  [{x['id']}] {x['question']}｜{' / '.join(map(str, counts))}（共 {len(x['keypoints'])} 个）｜"
                  f"接上正反向后资料 {len(runs['接上正反向'][i]['used'])} 条，补上 "
                  + "、".join(j for j in runs["接上正反向"][i]["used"] if j not in runs["主方案"][i]["used"]))
