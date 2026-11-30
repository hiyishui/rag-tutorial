"""第四章第五节示例：上下文增强——给每个条文块补上“出自哪部法规、哪一章”，再建索引。

本文件定义本节共用的索引和评测函数，供其他脚本复用。直接运行时比较三种做法：
原文；只在建索引时加上下文（重排仍看原文）；建索引和重排都用加了上下文的文字。
评测问题：24 个检索问题，加上第四章第四节 data/C4/routing_eval.json 里 6 个指明了法规的问题。
运行（在项目根目录）：uv run python code/C4/13_contextual_chunks.py
"""

import json
from importlib import import_module

import numpy as np

qt = import_module("11_query_transform")
cross, fusion, lexical, dist, basics = qt.cross, qt.fusion, qt.lexical, qt.dist, qt.basics


def with_context(chunk):
    """在条文前面加一行上下文：法规名；分章的法规再加上章名。"""
    chapter = f" {chunk.metadata['chapter']}" if chunk.metadata["chapter"] else ""
    return f"《{chunk.metadata['title']}》{chapter}\n{chunk.page_content}"


def load_eval():
    """返回（条文块列表，30 个问题，每题正确条文的下标）。前 24 题是检索问题，后 6 题指明了法规。"""
    chunks, items, gold = dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    names = lexical.names_of(chunks)
    routing = json.loads((lexical.ROOT / "data" / "C4" / "routing_eval.json").read_text(encoding="utf-8"))
    scoped = [x for x in routing if x["route"] == "search"]
    return chunks, questions + [x["question"] for x in scoped], golds + [names.index(f"《{x['law']}》{x['article']}") for x in scoped]


class Index:
    """一份索引：若干段文字，每段属于某一条条文（owners[i] 是第 i 段所属条文的下标）。

    原文索引里一条条文就是一段；父子块、多表示索引里，一条条文对应好几段。打分时，一条条文取它名下各段的最高分。
    """

    def __init__(self, texts, owners, n_articles):
        self.owners, self.n = np.array(owners), n_articles
        self.vectors = basics.normalize(basics.embed(texts))
        self.bm25 = lexical.BM25(texts)

    def by_article(self, scores):
        best = np.full(self.n, -np.inf)
        np.maximum.at(best, self.owners, scores)  # 每条条文取它名下各段的最高分
        return best

    def dense_scores(self, query_vector):
        return self.by_article(self.vectors @ query_vector)

    def bm25_scores(self, question):
        return self.by_article(self.bm25.scores(question))


def evaluate(reranker, questions, golds, index, rerank_texts, extra=None):
    """每题正确条文在三个环节的名次：向量检索、混合检索（BM25 + 向量，RRF 融合取前 20 条）、重排。

    rerank_texts 是重排时交给重排模型的条文文字；extra 是可选的第三路索引，只用它的向量分数参与融合。
    """
    query_vectors = basics.normalize(basics.embed(questions))
    ranks = []
    for question, g, qv in zip(questions, golds, query_vectors):
        dense = index.dense_scores(qv)
        routes = [fusion.top(index.bm25_scores(question)), fusion.top(dense)] + ([fusion.top(extra.dense_scores(qv))] if extra else [])
        cand = fusion.rrf(routes)[0][:fusion.TOP_N]
        order, _ = cross.rerank(reranker, question, [rerank_texts[i] for i in cand])
        ranks.append((fusion.rank_in(fusion.top(dense, index.n), g), fusion.rank_in(cand, g),
                      fusion.rank_in([cand[j] for j in order], g)))
    return ranks


def report(label, ranks):
    """一行汇总：24 个检索问题在三个环节的指标，6 个指明法规的问题重排后排第 1 名的个数。"""
    first24 = [fusion.summary([r[k] for r in ranks[:24]]) for k in range(3)]
    scoped = sum(r[2] == 1 for r in ranks[24:])
    print(f"{label}\n  24 题  向量 {first24[0]}  混合 {first24[1]}  重排 {first24[2]}；指明法规的 6 题重排后第 1 名：{scoped}/6")


def changes(questions, before, after, k=2):
    """列出第 k 个环节（默认重排）名次有变化的问题。"""
    for q, (b, a) in enumerate(zip(before, after)):
        if b[k] != a[k]:
            print(f"  {'第 ' + str(q + 1) + ' 题' if q < 24 else '指明法规'} {questions[q]}：第 {b[k]} 名 → 第 {a[k]} 名")


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, questions, golds = load_eval()
    texts, contextual = [c.page_content for c in chunks], [with_context(c) for c in chunks]
    print("== 1. 加了上下文的条文块（举两例）==")
    names = lexical.names_of(chunks)
    for name in ["《中华人民共和国劳动法》第五十条", "《超龄劳动者基本权益保障暂行规定》第十二条"]:
        print(contextual[names.index(name)][:60] + "…")

    print("\n== 2. 三种做法比较（每组三个数：第 1 名命中数 / 前 3 名命中数 / MRR）==")
    n, owners = len(chunks), list(range(len(chunks)))
    plain, ctx = Index(texts, owners, n), Index(contextual, owners, n)
    runs = {"原文": evaluate(reranker, questions, golds, plain, texts),
            "只在建索引时加上下文（重排看原文）": evaluate(reranker, questions, golds, ctx, texts),
            "建索引和重排都加上下文": evaluate(reranker, questions, golds, ctx, contextual)}
    for label, ranks in runs.items():
        report(label, ranks)

    print("\n== 3. 建索引和重排都加上下文后，重排名次有变化的问题 ==")
    changes(questions, runs["原文"], runs["建索引和重排都加上下文"])
    print("== 混合检索名次有变化的问题 ==")
    changes(questions, runs["原文"], runs["建索引和重排都加上下文"], k=1)
