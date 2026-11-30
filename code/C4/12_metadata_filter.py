"""第四章第四节示例：元数据过滤——从问题里识别出限定的法规，检索时只在这部法规里找。

识别法规名有两种做法：查简称表（规则），或者让大模型按 JSON Schema 输出（自查询）。
在 data/C4/routing_eval.json 的 6 个“限定法规”的问题上，比较不过滤和过滤后的检索效果。
运行（在项目根目录）：uv run python code/C4/12_metadata_filter.py
"""

import json
from importlib import import_module

qc = import_module("12_query_construction")
qt = qc.qt
SCOPE_SCHEMA = {  # 大模型的输出必须符合这个结构：law 只能是库里的法规全称之一，或者 null
    "type": "object",
    "properties": {"law": {"type": ["string", "null"], "enum": qc.LAWS + [None]}},
    "required": ["law"],
    "additionalProperties": False,
}
SCOPE_PROMPT = ("判断下面的问题是否限定在某一部法规里。可选的法规：{laws}。"
                "问题里明确提到其中某部法规（写全称或简称都算）时，law 填它的全称；没有提到时，law 填 null。\n\n问题：{question}")


def extract_law(question):
    """让大模型识别问题限定的法规。response_format 要求输出符合 SCOPE_SCHEMA 的 JSON。"""
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": SCOPE_PROMPT.format(laws="、".join(qc.LAWS), question=question)}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "scope", "schema": SCOPE_SCHEMA}},
        **qt.EXTRA)
    return json.loads(resp.choices[0].message.content)["law"]


def load_eval():
    return json.loads((qt.lexical.ROOT / "data" / "C4" / "routing_eval.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    chunks, _, _ = qt.dist.load_corpus()
    client = qc.build(chunks)
    reranker = qt.cross.load_reranker()
    scoped = [item for item in load_eval() if item["route"] == "search"]

    print("== 1. 识别问题限定的法规：查简称表 vs 大模型 ==")
    for item in scoped:
        print(f"{item['question']}\n  简称表：{qc.find_law(item['question'])}；大模型：{extract_law(item['question'])}")

    print("\n== 2. 正确条文排第几：不过滤 vs 只在这部法规里找（每格：混合检索 / 重排后）==")
    for item in scoped:
        target = f"《{item['law']}》{item['article']}"
        cells = []
        for law in [None, qc.find_law(item["question"])]:
            hybrid = [doc_id for doc_id, _ in qc.search(client, item["question"], law)]
            reranked = [doc_id for doc_id, _ in qc.search_and_rerank(client, reranker, item["question"], law)]
            cells.append(f"{hybrid.index(target) + 1} / {reranked.index(target) + 1}")
        print(f"不过滤 {cells[0]}，过滤后 {cells[1]}  {item['question']}")

    print("\n== 3. 不过滤时，排在正确条文前面的是什么（重排后）==")
    for item in scoped:
        target = f"《{item['law']}》{item['article']}"
        reranked = qc.search_and_rerank(client, reranker, item["question"])
        ahead = [f"{doc_id} {score:.3f}" for doc_id, score in reranked[:[d for d, _ in reranked].index(target)]]
        if ahead:
            print(f"{item['question']}\n  正确条文 {target}；排在前面的：{'，'.join(ahead)}")
