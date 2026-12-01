"""第六章第一节示例：生成评估——拒答、关键点、引用，并和不给资料的闭卷回答对比。

评测集的 41 题，先用第五章的链路回答（检索 3 条资料 + 第五章第一节的提示词），
再让同一个模型不看资料直接回答（闭卷）。闭卷回答也存下检索到的资料，供本节的评判模型检查。
回答缓存在 data/C6/cache/answers.json，再次运行时直接读取；要重新生成，删掉这个文件即可。
第一次运行要调用生成模型 82 次，本机约 5 分钟。
运行（在项目根目录）：uv run python code/C6/16_generation_eval.py
"""

import json
import time
from importlib import import_module

es = import_module("16_eval_set")
gen, metrics, pad = es.gen, es.metrics, es.pad
qt = gen.qt
CACHE = es.ROOT / "data" / "C6" / "cache" / "answers.json"
CLOSED_BOOK = "你是劳动法问答助手。请用不超过三句话回答用户的问题。"
EXAMPLES = [9, 16, 19]  # 第 5 部分展示的闭卷回答：说法比语料新、关键词对了数字错、条号编错


def closed_book(question):
    """闭卷：不给资料，直接问模型。"""
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "system", "content": CLOSED_BOOK}, {"role": "user", "content": question}],
        temperature=0, seed=42, **qt.EXTRA)
    return resp.choices[0].message.content.strip()


def load_answers(items):
    """读取缓存的回答；没有缓存就生成并保存。每题记录：资料（编好号的上下文）、资料的条文名、RAG 回答、闭卷回答。"""
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    records, start = [], time.perf_counter()
    for x in items:
        docs, _ = retriever(x["question"])
        context = gen.build_context([retriever.texts[i] for i in docs])
        records.append({"id": x["id"], "question": x["question"], "context": context, "docs": [names[i] for i in docs],
                        "rag": gen.generate(x["question"], context)[0], "closed": closed_book(x["question"])})
    print(f"（生成了 {2 * len(items)} 个回答，用时 {time.perf_counter() - start:.0f} s）\n")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return records


def judge_rules(item, record):
    """用规则给一题打分：是否拒答；RAG、闭卷各命中几个关键点；RAG 引用了几条依据条文、有没有超出范围的编号。

    关键点在用户看到的回答上检查：RAG 回答里的 [n] 先换成【《法规名》第X条】（第五章第一节的 render）。
    """
    cited = gen.cited_numbers(record["rag"])
    shown = gen.render(record["rag"], record["docs"])
    cited_names = {record["docs"][n - 1] for n in cited if 1 <= n <= len(record["docs"])}
    return {"refused": gen.REFUSAL in record["rag"] and not cited,
            "rag_hits": metrics.keypoint_hits(shown, item["keypoints"]),
            "closed_hits": metrics.keypoint_hits(record["closed"], item["keypoints"]),
            "cited_gold": sum(e in cited_names for e in item["evidence"]),
            "invalid": any(not 1 <= n <= len(record["docs"]) for n in cited)}


if __name__ == "__main__":
    items = es.load_eval_set()
    records = load_answers(items)
    results = [judge_rules(x, r) for x, r in zip(items, records)]

    print("== 1. 有依据条文的 37 题（关键点、依据条文都写成“命中数/总数”）==")
    print(f"{pad('题型', 16)}题数   RAG 关键点   RAG 引用依据   RAG 拒答   闭卷关键点")
    answerable = [(x, s) for x, s in zip(items, results) if x["evidence"]]
    groups = es.by_type([x for x, _ in answerable], answerable) | {"合计": answerable}
    for t, group in groups.items():
        points = sum(len(x["keypoints"]) for x, _ in group)
        rag = sum(sum(s["rag_hits"]) for _, s in group)
        closed = sum(sum(s["closed_hits"]) for _, s in group)
        cited = f"{sum(s['cited_gold'] for _, s in group)}/{sum(len(x['evidence']) for x, _ in group)}"
        print(f"{pad(t, 16)}{len(group):>4}{pad(f'{rag}/{points}', 13, True)}{pad(cited, 15, True)}"
              f"{sum(s['refused'] for _, s in group):>11}{pad(f'{closed}/{points}', 13, True)}")
    print(f"RAG 引用了超出范围的编号：{sum(s['invalid'] for s in results)} 题")

    print("\n== 2. 无依据的 4 题：应当拒答 ==")
    for x, r, s in zip(items, records, results):
        if x["type"] == "无依据":
            print(f"第 {x['id']} 题 {x['question']}\n  RAG：{r['rag']}\n  闭卷：{r['closed']}")

    print("\n== 3. RAG 回答没有命中全部关键点的题 ==")
    for x, r, s in zip(items, records, results):
        if x["keypoints"] and not all(s["rag_hits"]):
            missed = [p for p, h in zip(x["keypoints"], s["rag_hits"]) if not h]
            print(f"第 {x['id']} 题 {x['question']}（没命中：{'、'.join(missed)}）\n  {gen.render(r['rag'], r['docs'])}")

    print("\n== 4. RAG 回答没有引用全部依据条文的题：没引用的条文在不在交给模型的资料里 ==")
    for x, r, s in zip(items, records, results):
        if s["cited_gold"] < len(x["evidence"]):
            cited = {r["docs"][n - 1] for n in gen.cited_numbers(r["rag"]) if 1 <= n <= len(r["docs"])}
            missing = [f"{e}（{'在' if e in r['docs'] else '不在'}资料里）" for e in x["evidence"] if e not in cited]
            print(f"第 {x['id']} 题 没引用 {'、'.join(missing)}；引用了 {'、'.join(sorted(cited)) or '无'}")

    print("\n== 5. 闭卷回答举例 ==")
    for x, r, s in zip(items, records, results):
        if x["id"] in EXAMPLES:
            print(f"第 {x['id']} 题 {x['question']}（关键点 {x['keypoints']}，命中 {s['closed_hits']}）\n  {r['closed']}")
