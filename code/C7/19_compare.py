"""第七章第二节示例：在 4 道需要汇总多条法条的“全局问题”上，比较四种做法。

四种做法：固定流程（前 3 条）；多取一些（前 10 条）；图·局部检索；图·全局检索（社区摘要 map-reduce）。
评测数据 data/C7/global_eval.json：每题列出要答到的几个方面，每个方面有检查用的关键词和对应的标准条文。
判分只看带出处的内容：把回答按出处标记切成段，每处标记管它前面那段话。
答到：某段话含这个方面的关键词；出处对得上：这段话的出处里有这个方面的标准条文。
结果缓存在 data/C7/cache/graph_compare.json，再次运行时直接读取；第一次运行本机约 3 分钟。
运行（在项目根目录）：uv run python code/C7/19_compare.py
"""

import json
import re
import time
from importlib import import_module

gs = import_module("19_graph_search")
bg, retriever, names = gs.bg, gs.retriever, gs.names
metrics, pad = bg.ar.es.metrics, bg.ar.es.pad
ROOT = bg.ar.ROOT
QUESTIONS = json.loads((ROOT / "data" / "C7" / "global_eval.json").read_text(encoding="utf-8"))
CACHE = ROOT / "data" / "C7" / "cache" / "graph_compare.json"
MARKS = re.compile(r"(?:\s*【《[^】]+】)+|（《[^）]+）")
CITE = re.compile(r"《([^》]+)》((?:第[零一二三四五六七八九十百]+条[、，和及]?)+)")
LAWS = sorted({name[1:].split("》")[0] for name in names})


def full_law(law):
    """模型有时写简称，如“《劳动法》”，补全成语料里的全称；不是语料里的法规（如劳动合同法）原样返回。"""
    return next((full for full in LAWS if full.endswith(law)), law)


def cited(mark):
    """出处标记里的条文，统一成“《法规全称》第X条”。认两种写法：【《法规名》第X条】（可以连着几个）和（《法规名》第X条、第Y条）。"""
    return {f"《{full_law(law)}》{num}" for law, nums in CITE.findall(mark) for num in re.findall(r"第[零一二三四五六七八九十百]+条", nums)}


def segments(answer):
    """把回答切成 [(一段话, 它引用的条文)]。最后没有出处的文字（多半是“资料中没有找到依据……”）不计。"""
    pieces, start = [], 0
    for m in MARKS.finditer(answer):
        pieces.append((answer[start:m.start()].strip("；。，、 \n"), cited(m.group())))
        start = m.end()
    return pieces


def hits(answer, aspect):
    """含这个方面关键词的段落。"""
    keys = [metrics.normalize(k) for k in aspect["keywords"].split("|")]
    return [(text, arts) for text, arts in segments(answer) if any(k in metrics.normalize(text) for k in keys)]


def score(answer, aspects):
    """返回（答到的方面数，出处对得上的方面数）。"""
    found = [hits(answer, a) for a in aspects]
    return sum(map(bool, found)), sum(any(arts & set(a["articles"]) for _, arts in h) for a, h in zip(aspects, found))


def run_all(graph, summaries):
    """四种做法各回答 4 题，记下回答、交给模型的资料、调用模型次数和用时；全局检索还记下每个社区的部分回答。"""
    def fixed(k):
        def run(q):
            docs, _ = retriever(q, k)
            return {"answer": gs.answer_with(q, docs), "sources": [names[i] for i in docs], "calls": 1}
        return run

    def local(q):
        _, docs = gs.local_search(q, graph)
        return {"answer": gs.answer_with(q, docs), "sources": [names[i] for i in docs], "calls": 1}

    def global_(q):
        answer, partials = gs.global_search(q, summaries)
        used = gs.relevant(partials)
        return {"answer": answer, "sources": [a for i in used for a in summaries[i]["articles"]],
                "calls": len(partials) + bool(used), "partials": partials}

    results = {}
    for label, run in [("固定流程（前 3 条）", fixed(3)), ("多取一些（前 10 条）", fixed(10)), ("图·局部检索", local), ("图·全局检索", global_)]:
        results[label] = []
        for x in QUESTIONS:
            start = time.perf_counter()
            record = run(x["question"])
            results[label].append({**record, "seconds": time.perf_counter() - start})
    return results


def load_results():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    graph, _ = bg.build_graph()
    results = run_all(graph, gs.load_summaries(bg.communities(graph)))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    results = load_results()
    total = sum(len(x["aspects"]) for x in QUESTIONS)
    gold = [{a for asp in x["aspects"] for a in asp["articles"]} for x in QUESTIONS]
    print(f"== 1. 4 道全局问题汇总（共 {total} 个方面，标准条文 {sum(map(len, gold))} 条）==")
    print(f"{pad('做法', 22)}答到的方面  出处对得上  标准条文在资料里  调用模型  平均用时")
    for label, records in results.items():
        scores = [score(r["answer"], x["aspects"]) for x, r in zip(QUESTIONS, records)]
        in_context = sum(len(g & set(r["sources"])) for g, r in zip(gold, records))
        print(f"{pad(label, 22)}{sum(s[0] for s in scores):>7}/{total}{sum(s[1] for s in scores):>9}/{total}"
              f"{in_context:>13}/{sum(map(len, gold))}{sum(r['calls'] for r in records) / len(records):>10.1f}"
              f"{sum(r['seconds'] for r in records) / len(records):>9.1f} s")
    print("注：图·全局检索交给模型的是社区摘要，“标准条文在资料里”算的是标准条文所在的社区有没有被用上。")

    print("\n== 2. 每道题：答到的方面 / 出处对得上 ==")
    print(pad("做法", 22) + "".join(pad(f"{x['id']}（{len(x['aspects'])} 个方面）", 18) for x in QUESTIONS))
    for label, records in results.items():
        cells = ["{}/{}".format(*score(r["answer"], x["aspects"])) for x, r in zip(QUESTIONS, records)]
        print(pad(label, 22) + "".join(pad(c, 18) for c in cells))

    print("\n== 3. 答到了、出处却对不上的方面 ==")
    for label, records in results.items():
        for x, r in zip(QUESTIONS, records):
            for a in x["aspects"]:
                found = hits(r["answer"], a)
                if found and not any(arts & set(a["articles"]) for _, arts in found):
                    text, arts = found[0]
                    print(f"[{label}] {x['id']}「{a['aspect']}」应引用 {'、'.join(a['articles'])}；"
                          f"回答写的是：{text.splitlines()[-1].strip()}（出处：{'、'.join(sorted(arts))}）")
