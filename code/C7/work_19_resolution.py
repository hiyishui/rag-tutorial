"""第七章第二节练习 3 参考答案：调 Louvain 的 resolution，看社区分得粗细怎样影响全局检索。

resolution 越小，社区越少越大：要写的摘要少，每题调用模型的次数也少，但一段摘要要概括更多条文。
resolution=1.0 直接读正文的结果（社区摘要和 19_compare.py 的缓存）；0.5 和 2.0 要重新写摘要、在 4 道全局问题上跑全局检索，
结果缓存在 data/C7/cache/，第一次运行本机约 7 分钟。
运行（在项目根目录）：uv run python code/C7/work_19_resolution.py
"""

import json
import time
from importlib import import_module

cmp = import_module("19_compare")
gs, bg, pad = cmp.gs, cmp.bg, cmp.pad
CACHE = cmp.CACHE.parent


def global_results(graph, resolution):
    """返回（社区摘要，4 道题的全局检索结果）。"""
    if resolution == 1.0:
        return json.loads(gs.SUMMARIES.read_text(encoding="utf-8")), cmp.load_results()["图·全局检索"]
    summaries = gs.load_summaries(bg.communities(graph, resolution), CACHE / f"summaries_r{resolution}.json")
    path = CACHE / f"global_r{resolution}.json"
    if path.exists():
        return summaries, json.loads(path.read_text(encoding="utf-8"))
    records = []
    for x in cmp.QUESTIONS:
        start = time.perf_counter()
        answer, partials = gs.global_search(x["question"], summaries)
        records.append({"answer": answer, "calls": len(partials) + bool(gs.relevant(partials)), "seconds": time.perf_counter() - start})
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return summaries, records


if __name__ == "__main__":
    graph, _ = bg.build_graph()
    total = sum(len(x["aspects"]) for x in cmp.QUESTIONS)
    print(f"{pad('resolution', 12)}{pad('写了摘要的社区', 16)}{pad('最大社区', 10)}{pad('答到的方面', 12)}{pad('出处对得上', 12)}"
          f"{pad('每题调用模型', 14)}平均用时  各题答到的方面（G1~G4）")
    for resolution in [0.5, 1.0, 2.0]:
        summaries, records = global_results(graph, resolution)
        scores = [cmp.score(r["answer"], x["aspects"]) for x, r in zip(cmp.QUESTIONS, records)]
        print(f"{pad(str(resolution), 12)}{pad(str(len(summaries)), 16)}{pad(str(max(len(s['articles']) for s in summaries)) + ' 条', 10)}"
              f"{pad(f'{sum(s[0] for s in scores)}/{total}', 12)}{pad(f'{sum(s[1] for s in scores)}/{total}', 12)}"
              f"{pad(f'{sum(r['calls'] for r in records) / len(records):.1f}', 14)}"
              f"{sum(r['seconds'] for r in records) / len(records):>5.1f} s  {' '.join(str(s[0]) for s in scores)}")
    print(f"\n== resolution=0.5 时 G1 的回答 ==\n{global_results(graph, 0.5)[1][0]['answer']}")
