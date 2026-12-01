"""第六章第一节示例：检索评估——在评测集上按题型统计 Hit@1、Hit@3、Recall@3 和 MRR。

比较两种做法，都是混合检索取 20 条再重排（第四章第一、二节）：
条文原文；条文前加上法规名和章名（第四章第五节的上下文增强，也是第五章用的检索链路）。
只评有依据条文的 37 题；无依据的 4 题没有正确条文，算不了检索指标，留到生成评估里看拒答。
运行（在项目根目录）：uv run python code/C6/16_retrieval_eval.py
"""

from importlib import import_module

import numpy as np

es = import_module("16_eval_set")
gen, metrics, pad = es.gen, es.metrics, es.pad
cc, fusion, basics, cross = gen.cc, gen.fusion, gen.basics, gen.cross
COLUMNS = ["Hit@1", "Hit@3", "Recall@3", "MRR"]


def rerank_orders(index, rerank_texts, reranker, questions, vectors=None):
    """每题的检索结果：混合检索取 20 条，重排后的条文下标列表。vectors 是向量一路用的查询向量，默认用问题本身的向量。"""
    vectors = basics.normalize(basics.embed(questions)) if vectors is None else vectors
    orders = []
    for question, qv in zip(questions, vectors):
        cand = fusion.rrf([fusion.top(index.bm25_scores(question)), fusion.top(index.dense_scores(qv))])[0][:fusion.TOP_N]
        order, _ = cross.rerank(reranker, question, [rerank_texts[i] for i in cand])
        orders.append([cand[j] for j in order])
    return orders


def score_rows(orders, golds):
    """每题四个数：Hit@1、Hit@3、Recall@3、倒数排名。"""
    rows = []
    for order, gold in zip(orders, golds):
        ranks = metrics.ranks_of(order, gold)
        rows.append([metrics.hit_at(ranks, 1), metrics.hit_at(ranks), metrics.recall_at(ranks), metrics.reciprocal_rank(ranks)])
    return rows


def run(questions, golds, labels=("原文", "加上下文")):
    """两种做法（或 labels 指定的其中一种）各跑一遍，返回 {做法: (检索结果, 每题指标)}。"""
    chunks, _, _ = cc.dist.load_corpus()
    reranker = cross.load_reranker()
    texts, contextual = [c.page_content for c in chunks], [cc.with_context(c) for c in chunks]
    owners = list(range(len(chunks)))
    results = {}
    for label, docs in [("原文", texts), ("加上下文", contextual)]:
        if label not in labels:
            continue
        orders = rerank_orders(cc.Index(docs, owners, len(chunks)), docs, reranker, questions)
        results[label] = (orders, score_rows(orders, golds))
    return results


def load_answerable():
    """有依据条文的题：返回（题目列表，每题正确条文的下标列表）。"""
    chunks, _, _ = cc.dist.load_corpus()
    names = cc.lexical.names_of(chunks)
    items = [x for x in es.load_eval_set() if x["evidence"]]
    return items, [[names.index(e) for e in x["evidence"]] for x in items]


if __name__ == "__main__":
    items, golds = load_answerable()
    results = run([x["question"] for x in items], golds)
    names = cc.lexical.names_of(cc.dist.load_corpus()[0])

    for label, (_, rows) in results.items():
        print(f"== {label}：按题型统计（Hit@1、Hit@3 是题数，Recall@3、MRR 是平均值）==")
        print(f"{pad('题型', 16)}题数{''.join(pad(c, 10, right=True) for c in COLUMNS)}")
        groups = es.by_type(items, rows) | {"全部": rows}
        for t, group in groups.items():
            arr = np.array(group)
            cells = [f"{arr[:, 0].sum():.0f}", f"{arr[:, 1].sum():.0f}", f"{arr[:, 2].mean():.3f}", f"{arr[:, 3].mean():.3f}"]
            print(f"{pad(t, 16)}{len(group):>4}{''.join(pad(c, 10, right=True) for c in cells)}")
        print()

    for label, (orders, rows) in results.items():
        print(f"== {label}：正确条文没有全部进前 3 名的题（条文后面是名次，- 表示没进前 20 名）==")
        for x, order, gold, row in zip(items, orders, golds, rows):
            if row[2] < 1:
                ranks = "、".join(f"{names[g]} {r or '-'}" for g, r in zip(gold, metrics.ranks_of(order, gold)))
                print(f"第 {x['id']} 题（{x['type']}）{x['question']}：{ranks}；前 3 名 {'、'.join(names[i] for i in order[:3])}")
