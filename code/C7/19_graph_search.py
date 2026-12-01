"""第七章第二节示例：用图检索——局部检索沿着实体找条文，全局检索像 GraphRAG 那样汇总各社区的摘要。

局部检索：在问题里找出图中的实体（如“女职工”），取出这些实体连到的全部条文，以及和这些条文有引用关系的条文，用重排模型排序后取前 10 条生成。
全局检索：先给每个至少含 2 条条文的社区写一段摘要（缓存在 data/C7/community_summaries.json）；
回答时，让每段摘要各写一份部分回答（无关的标出来），再把有关的合并成最终回答（map-reduce）。
第 1、2 部分用 G2 演示两种检索；第 3 部分列出 G3 局部检索的全部候选和重排后的顺序。
第一次运行要写社区摘要，本机约 1.5 分钟；之后直接读取。
运行（在项目根目录）：uv run python code/C7/19_graph_search.py
"""

import json
import time
from importlib import import_module

bg = import_module("19_build_graph")
gen, qt, retriever, names, cross = bg.gen, bg.qt, bg.retriever, bg.names, bg.gen.cross
SUMMARIES = bg.ar.ROOT / "data" / "C7" / "community_summaries.json"
LOCAL_K = 10
SUMMARIZE = ("下面是一组相关的法条。用一段话概括它们规定了什么，每个要点后面用括号注明出处，如（《中华人民共和国劳动法》第六十条）。"
             "只写法条里有的内容。\n\n{articles}")
MAP = ("根据下面这段法条摘要，回答问题中和它有关的部分，保留摘要里注明的出处。摘要和问题无关时，relevant 为 false，points 为空字符串。"
       "\n\n<摘要>\n{summary}\n</摘要>\n\n问题：{question}")
MAP_SCHEMA = {"type": "object", "properties": {"relevant": {"type": "boolean"}, "points": {"type": "string"}},
              "required": ["relevant", "points"], "additionalProperties": False}
REDUCE = ("下面是从几组法条摘要里得到的部分回答。把它们合并成对问题的完整回答：去掉重复，按要点分条，每个要点保留括号里的出处。"
          "只用部分回答里的内容。\n\n{partials}\n\n问题：{question}")


def chat(prompt, schema=None):
    """调用生成模型（关闭思考，temperature 0）；给出 schema 时按 JSON Schema 输出并解析。"""
    extra = {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}} if schema else {}
    resp = qt.llm.chat.completions.create(model=qt.MODEL, messages=[{"role": "user", "content": prompt}],
                                          temperature=0, seed=bg.SEED, **qt.EXTRA, **extra)
    text = resp.choices[0].message.content.strip()
    return json.loads(text) if schema else text


def local_search(question, graph, k=LOCAL_K):
    """返回（问题里认出的实体，交给模型的条文下标）。k=None 时返回全部候选。实体只认 3 个字以上的，太短的容易误配。"""
    entities = [n for n, d in graph.nodes(data=True) if d["kind"] == "entity" and len(n) >= 3 and n in question]
    found = set()
    for e in entities:
        for article in graph.neighbors(e):
            found.add(graph.nodes[article]["index"])
            found.update(graph.nodes[n]["index"] for n in graph.neighbors(article) if graph.nodes[n]["kind"] == "article")
    found = sorted(found)
    if not found:
        return entities, []
    order, _ = cross.rerank(retriever.reranker, question, [retriever.texts[i] for i in found])
    return entities, [found[j] for j in order[:k]]


def answer_with(question, docs):
    """用第五章第一节的提示词，依据这些条文生成回答。"""
    answer, _ = gen.generate(question, gen.build_context([retriever.texts[i] for i in docs]))
    return gen.render(answer, [names[i] for i in docs])


def load_summaries(groups, path=SUMMARIES):
    """每个社区（至少 2 条条文）的摘要：[{"articles": [条文名...], "summary": 摘要}]。没有缓存时调用模型生成。"""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    summaries = [{"articles": [names[i] for i in g],
                  "summary": chat(SUMMARIZE.format(articles="\n\n".join(retriever.texts[i] for i in g)))}
                 for g in groups if len(g) >= 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    return summaries


def global_search(question, summaries):
    """map：每段摘要各写一份部分回答；reduce：把有关的部分回答合并。返回（回答，每个社区的部分回答）。"""
    partials = [chat(MAP.format(summary=s["summary"], question=question), MAP_SCHEMA) for s in summaries]
    used = relevant(partials)
    if not used:
        return gen.REFUSAL, partials
    merged = "\n\n".join(f"【部分回答 {n}】{partials[i]['points']}" for n, i in enumerate(used, start=1))
    return chat(REDUCE.format(partials=merged, question=question)), partials


def relevant(partials):
    """判为和问题有关、而且写了内容的社区序号。调用模型的次数是社区数，有这样的社区时再加 1 次 reduce。"""
    return [i for i, p in enumerate(partials) if p["relevant"] and p["points"]]


if __name__ == "__main__":
    graph, _ = bg.build_graph()
    summaries = load_summaries(bg.communities(graph))
    questions = json.loads((bg.ar.ROOT / "data" / "C7" / "global_eval.json").read_text(encoding="utf-8"))
    question = questions[1]["question"]
    print(f"== 社区摘要：{len(summaries)} 段（只含 1 条条文的社区不写摘要）==")
    print(f"举例（{len(summaries[0]['articles'])} 条）：{summaries[0]['summary'][:120]}……")

    print(f"\n== 1. 局部检索：{question} ==")
    start = time.perf_counter()
    entities, docs = local_search(question, graph)
    print(f"认出的实体：{'、'.join(entities)}；交给模型的条文：{'、'.join(bg.short(names[i]) for i in docs)}")
    print(f"【回答】{answer_with(question, docs)}（{time.perf_counter() - start:.1f} 秒）")

    print(f"\n== 2. 全局检索：{question} ==")
    start = time.perf_counter()
    answer, partials = global_search(question, summaries)
    used = relevant(partials)
    print(f"有关的社区 {len(used)} 个：" + "；".join(f"{len(summaries[i]['articles'])} 条，含{bg.short(summaries[i]['articles'][0])}等" for i in used))
    print(f"【回答】{answer}（调用模型 {len(partials) + bool(used)} 次，{time.perf_counter() - start:.1f} 秒）")

    print(f"\n== 3. 局部检索的全部候选：{questions[2]['question']} ==")
    entities, ranked = local_search(questions[2]["question"], graph, k=None)
    print(f"认出的实体：{'、'.join(entities)}；候选 {len(ranked)} 条，重排后依次是：{'、'.join(bg.short(names[i]) for i in ranked)}")
