"""第四章第四节示例：路由——判断一个问题该走哪条路：按条号直达、查法规信息表（Text2SQL），还是在条文里检索。

比较三种路由：只用规则、只用大模型、规则优先（条号用规则判断，其余交给大模型）。
评测问题：24 个检索问题 + data/C4/routing_eval.json 的 16 个问题，另有 5 个写规则时没见过的换说法问题。
最后在 24 个问题上比较：加了路由之后，正确条文的名次有没有变化。
运行（在项目根目录）：uv run python code/C4/12_router.py
"""

import functools
import json
import re
import time
from importlib import import_module

qc = import_module("12_query_construction")
mf = import_module("12_metadata_filter")
qt, fusion = qc.qt, qc.fusion
META_WORDS = re.compile(r"几部|多少部|哪些法规|哪一部|哪天施行|什么时候施行|公布|效力级别|司法解释|行政法规|部门规章")
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": ["article", "meta", "search"]},
                   "law": {"type": ["string", "null"], "enum": qc.LAWS + [None]}},
    "required": ["route", "law"],
    "additionalProperties": False,
}
ROUTE_PROMPT = """判断用户的问题属于哪一类：
- article：问某一条的内容，并且问题里写明了条号，如“第四十四条”“第3条”。
- meta：问法规这份文件本身的信息：有几部、有哪些、叫什么、属于什么效力级别、哪天公布或施行、有没有修改过。
- search：问法规里规定了什么，比如权利、义务、标准、期限、程序、由哪个部门负责，要到条文内容里找答案。
另外判断问题是否限定在某一部法规里（可选：{laws}），问题里明确写出法规名称时 law 填全称，否则填 null。

问题：{question}"""
HELD_OUT = [("劳动法是哪一年开始实行的？", "meta"), ("国务院制定的条例一共有多少？", "meta"),
            ("收录的规定里，最新的是哪个？", "meta"), ("工伤保险条例修订过吗？", "meta"),
            ("司法解释对退休返聘有什么规定？", "search")]


def rule_route(question):
    """规则路由：有条号走 article；有统计类关键词走 meta；其余走 search。"""
    if qc.parse_article(question):
        return "article"
    return "meta" if META_WORDS.search(question) else "search"


@functools.cache  # 同一个问题只问一次大模型（temperature=0，再问结果也一样）
def llm_route(question):
    """大模型路由：按 JSON Schema 输出类别和限定的法规。"""
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": ROUTE_PROMPT.format(laws="、".join(qc.LAWS), question=question)}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "route", "schema": ROUTE_SCHEMA}},
        **qt.EXTRA)
    return json.loads(resp.choices[0].message.content)


def route(question):
    """规则优先 + 校验：有条号就直达；没有条号时由大模型在 meta 和 search 之间选。法规名只认简称表，不用大模型给的。"""
    parsed = qc.parse_article(question)
    if parsed:
        return {"route": "article", "law": parsed[0]}
    decision = llm_route(question)
    return {"route": "meta" if decision["route"] == "meta" else "search", "law": qc.find_law(question)}  # 没有条号，说 article 也不能直达


if __name__ == "__main__":
    chunks, items, gold = qt.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    expected = [(q, "article" if k in (16, 17) else "search") for k, q in enumerate(questions)]  # 第 17、18 题写了条号
    expected += [(x["question"], x["route"]) for x in mf.load_eval()]

    print(f"== 1. 路由准确率（{len(expected)} 个问题）==")
    start = time.perf_counter()
    decisions = {q: llm_route(q) for q, _ in expected}
    seconds = (time.perf_counter() - start) / len(expected)
    methods = {"规则": rule_route, "大模型": lambda q: decisions[q]["route"], "规则优先 + 校验": lambda q: route(q)["route"]}
    for name, method in methods.items():
        wrong = [(q, want, got) for q, want in expected if (got := method(q)) != want]
        print(f"{name}：{len(expected) - len(wrong)}/{len(expected)} 正确")
        for q, want, got in wrong:
            print(f"  ✗ {q}（应为 {want}，判成 {got}）")
    print(f"大模型路由平均每题 {seconds:.2f} s")
    invented = [(q, d["law"]) for q, d in decisions.items() if d["law"] and qc.find_law(q) is None]
    print(f"大模型给 {len(invented)} 个问题填了问题里没写出的法规：")
    for q, law in invented:
        print(f"  {q} → {law}")

    print(f"\n== 2. 换个说法：写规则时没见过的 {len(HELD_OUT)} 个问题 ==")
    for q, want in HELD_OUT:
        print(f"{q}（应为 {want}）规则：{rule_route(q)}；大模型：{llm_route(q)['route']}")

    print("\n== 3. 24 个问题：加了路由之后，正确条文排第几 ==")
    client = qc.build(chunks)
    reranker = qt.cross.load_reranker()
    names = qt.lexical.names_of(chunks)
    before, after = [], []
    for k, (question, g) in enumerate(zip(questions, golds)):
        target = names[g]
        ranked = [doc_id for doc_id, _ in qc.search_and_rerank(client, reranker, question)]
        before.append(ranked.index(target) + 1 if target in ranked else None)
        decision = route(question)
        if decision["route"] == "article":
            law, number, _ = qc.parse_article(question)
            ranked = [f"《{row['law']}》{row['article']}" for row in qc.lookup(client, number, law)]
        elif decision["route"] == "meta":
            ranked = []  # 走了 Text2SQL，不会返回条文
        elif decision["law"]:
            ranked = [doc_id for doc_id, _ in qc.search_and_rerank(client, reranker, question, decision["law"])]
        after.append(ranked.index(target) + 1 if target in ranked else None)
        if after[-1] != before[-1]:
            print(f"第 {k + 1} 题 {question}：走 {decision['route']}，正确条文从第 {before[-1]} 名变为第 {after[-1]} 名")
    print(f"第 1 名命中数 / 前 3 名命中数 / MRR：混合检索 + 重排 {fusion.summary(before)}，加路由后 {fusion.summary(after)}")
