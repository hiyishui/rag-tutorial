"""第九章第一节实验：查对照表，在问题后面补上法律用语，有没有用？

三种做法：原问题（主方案）；对照表（query.py 的 glossary）；模型写的用语（让模型写出问题里口语说法对应的法律用语，
同样补在原问题后面）。检索和重排都用补过的问题，问题里有条号的不变换。
两套题：本项目的评测集（有依据的 42 题），以及第六章的评测集（有依据的 37 题去掉和本项目重复的 1 题，剩 36 题）。
对照表是作者看过本项目评测集的失分题以后写的，第六章的题没有参与，用来检验它是不是只对写表时看过的题有用。
第六章的题是为 3 部法规写的，在 19 份文件的语料里，有的题还有没标出来的依据，所以只比较几种做法的差别，不看绝对分数。
最后在本项目的题上看：用了对照表，BM25 和重排还要不要（第八章第六节 3.6 节的约定）。
模型写的用语缓存在 data/project/cache/27_transforms.json。第一次运行约 4 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/27_glossary.py
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import llm  # noqa: E402
from modules import query as qu  # noqa: E402
from modules import retrieval as rt  # noqa: E402

CACHE = config.CACHE / "27_transforms.json"
TERMS = ("你是法律检索助手。用户提问常用日常口语，劳动法律法规的条文使用规范的法律用语。"
         "请写出下面问题里的日常说法在法律条文中对应的法律用语，用于检索条文。"
         "不要回答问题，不要写法规名称、条号或数字。用顿号分隔，只输出这些法律用语。\n\n问题：{question}")
METHODS = ["原问题", "对照表", "模型写的用语"]
SHOW = {"本项目的评测集": [23, 28, 36], "第六章的评测集": [5, 25]}  # 打印模型写的用语的题
STAGES = ["向量", "融合", "向量 + 重排", "融合 + 重排"]


def plain(question):
    """去掉空白和标点，用来找两套题里重复的问题。"""
    return re.sub(r"[\s，。？！、“”\"]", "", question)


def queries(question, glossary, cache):
    """三种做法各自拿去检索的问题。模型写的用语每题只生成一次，存进 cache。"""
    if rt.parse(question)[1]:
        return dict.fromkeys(METHODS, question)
    if question not in cache:
        start = time.perf_counter()
        text = llm.chat([{"role": "user", "content": TERMS.format(question=question)}], max_tokens=100).strip()
        cache[question] = {"text": text, "seconds": time.perf_counter() - start}
    return {"原问题": question, "对照表": qu.expand(question, glossary), "模型写的用语": f"{question}（{cache[question]['text']}）"}


def stages(retriever, query):
    """检索的四种组合，同第八章第六节：只用向量、两路融合，各自重排或不重排。条号直达的题都用取出的那几条。"""
    laws, numbers = rt.parse(query)
    if len(laws) == 1 and numbers:
        return dict.fromkeys(STAGES, retriever.lookup(laws[0], numbers))
    dense = [i for i, _ in retriever.search(query, "dense", n=50)]
    fused = [i for i, _ in retriever.hybrid(query)]
    return {"向量": dense, "融合": fused, "向量 + 重排": [i for i, _ in retriever.rerank(query, dense[:rt.TOP_N])],
            "融合 + 重排": [i for i, _ in retriever.rerank(query, fused)]}


def summary(items, ranks):
    """{做法: {指标: 每题的值}}。"""
    return {m: {"Recall@20": [ev.recall_at(r, 20) for r in rk], "Hit@5": [ev.hit_at(r) for r in rk],
                "Recall@5": [ev.recall_at(r) for r in rk], "MRR": [ev.reciprocal_rank(r) for r in rk]}
            for m, rk in ranks.items()}


def show(title, items, metrics, ranks, asked):
    print(title)
    print(dp.pad("做法", 14) + "".join(dp.pad(k, 11, True) for k in ("Recall@20", "Hit@5", "Recall@5", "MRR")))
    for m in METHODS:
        print(dp.pad(m, 14) + "".join(dp.pad(f"{np.mean(v):.3f}", 11, True) for v in metrics[m].values()))
    for m in METHODS[1:]:
        for k in ("Recall@5", "MRR"):
            diff, low, high = ev.paired_bootstrap(metrics["原问题"][k], metrics[m][k])
            better = sum(a > b for a, b in zip(metrics[m][k], metrics["原问题"][k]))
            worse = sum(a < b for a, b in zip(metrics[m][k], metrics["原问题"][k]))
            print(f"  原问题 → {dp.pad(m, 12)}{dp.pad(k, 9)}{diff:+.3f}  [{low:+.3f}, {high:+.3f}]  变好 {better} 题，变差 {worse} 题")
    print("  依据的名次变了的题（原问题 → 对照表；- 表示前 20 名里没有）：")
    for x, a, b, q in zip(items, ranks["原问题"], ranks["对照表"], asked):
        if a != b:
            fmt = lambda rk: "/".join(str(r) if r and r <= 20 else "-" for r in rk)  # noqa: E731
            print(f"    [{x['id']}] {q['对照表']}：{fmt(a)} → {fmt(b)}")


if __name__ == "__main__":
    base = rt.Retriever()
    base.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好
    glossary = qu.load_glossary()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    terms = cache.setdefault("terms", {})
    project = [x for x in ev.load_eval_set() if x["evidence"]]
    seen = {plain(x["question"]) for x in ev.load_eval_set()}
    chapter6 = json.loads((config.ROOT / "data" / "C6" / "eval_set.json").read_text(encoding="utf-8"))
    duplicates = [x["question"] for x in chapter6 if x["evidence"] and plain(x["question"]) in seen]
    chapter6 = [x for x in chapter6 if x["evidence"] and plain(x["question"]) not in seen]

    print("== 1. 对照表 ==")
    print(f"{len(glossary)} 个法律用语，{sum(map(len, glossary.values()))} 种口语说法；检查："
          + ("、".join(qu.check_glossary(glossary, base.records)) or "每个法律用语都在条文里出现过"))
    print(f"第六章去掉和本项目重复的 {len(duplicates)} 题：{'、'.join(duplicates)}")

    results = {}
    for name, items in (("本项目的评测集", project), ("第六章的评测集", chapter6)):
        asked = [queries(x["question"], glossary, terms) for x in items]
        runs = [{m: stages(base, q[m]) for m in METHODS} for q in asked]
        ranks = {m: [ev.ranks_of(run[m]["融合 + 重排"], ev.slots(x)) for x, run in zip(items, runs)] for m in METHODS}
        results[name] = (items, asked, runs)
        expanded = sum(q["对照表"] != x["question"] for x, q in zip(items, asked))
        show(f"\n== {2 if name.startswith('本') else 3}. {name}（{len(items)} 题，对照表补了 {expanded} 题；检索 + 重排）==",
             items, summary(items, ranks), ranks, asked)
        print("  模型写的用语（节选）：")
        for x, q in zip(items, asked):
            if x["id"] in SHOW[name]:
                print(f"    [{x['id']}] {q['模型写的用语']}")
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== 4. 用了对照表，BM25 和重排还要不要？（本项目的评测集，Recall@5 / MRR）==")
    items, asked, runs = results["本项目的评测集"]
    print(dp.pad("检索", 14) + "".join(dp.pad(m, 18, True) for m in METHODS[:2]))
    table = {}
    for s in STAGES:
        row = dp.pad(s, 14)
        for m in METHODS[:2]:
            rk = [ev.ranks_of(run[m][s], ev.slots(x)) for x, run in zip(items, runs)]
            table[s, m] = {"Recall@5": [ev.recall_at(r) for r in rk], "MRR": [ev.reciprocal_rank(r) for r in rk]}
            row += dp.pad(f"{np.mean(table[s, m]['Recall@5']):.3f} / {np.mean(table[s, m]['MRR']):.3f}", 18, True)
        print(row)
    for before, after, label in (("向量 + 重排", "融合 + 重排", "BM25 的作用（重排后）"), ("融合", "融合 + 重排", "重排的作用（融合后）"),
                                 ("向量", "融合 + 重排", "主方案比只用向量")):
        print(f"{label}：{before} → {after}")
        for m in METHODS[:2]:
            parts = [f"{k} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k in ("Recall@5", "MRR")
                     for d, lo, hi in [ev.paired_bootstrap(table[before, m][k], table[after, m][k])]]
            print(f"  {dp.pad(m, 8)}{'；'.join(parts)}")
