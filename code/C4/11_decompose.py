"""第四章第三节示例：问题分解——把一个包含几个小问题的提问拆开，分别检索，再合并结果。

用 data/C4/compound_eval.json 的 6 个复合问题（每题有两条依据条文），在相同的条文数量下比较：
原问题直接检索取前 K×m 条，和拆成 m 个小问题、每个取前 K 条后合并。
运行（在项目根目录）：uv run python code/C4/11_decompose.py
"""

import json
from importlib import import_module

qt = import_module("11_query_transform")
cross, fusion, lexical = qt.cross, qt.fusion, qt.lexical
DECOMPOSE = ("下面的问题可能包含几个需要分别查找法律依据的小问题。请把它拆成几个独立的检索查询，每行一个，"
             "每个查询都要能单独看懂；如果只有一个问题，就原样输出一行。不要回答问题，不要编号，不要输出其他内容。\n\n问题：{question}")


def decompose(question):
    return qt.lines(qt.chat(DECOMPOSE.format(question=question)))


def search(searcher, reranker, query, k):
    """混合检索取 20 条候选，用这个查询重排，返回前 k 条的下标。"""
    cand = searcher.hybrid(query)
    order, _ = cross.rerank(reranker, query, [searcher.texts[i] for i in cand])
    return [cand[j] for j in order[:k]]


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, _, _ = qt.dist.load_corpus()
    searcher, names = qt.Searcher(chunks), lexical.names_of(chunks)
    index = {name: i for i, name in enumerate(names)}  # “《法规名》第X条”唯一确定一条条文
    compound = json.loads((lexical.ROOT / "data" / "C4" / "compound_eval.json").read_text(encoding="utf-8"))
    subs = [decompose(item["question"]) for item in compound]

    for k in [1, 2]:
        found = {"原问题": 0, "分解后": 0}
        print(f"== 每个小问题取前 {k} 条（原问题取同样多条）==")
        for item, parts in zip(compound, subs):
            evidence = [index[e["law"] + e["article"]] for e in item["evidence"]]
            direct = search(searcher, reranker, item["question"], k * len(parts))
            merged = []
            for part in parts:
                merged += [i for i in search(searcher, reranker, part, k) if i not in merged]
            hit_direct, hit_merged = sum(e in direct for e in evidence), sum(e in merged for e in evidence)
            found["原问题"] += hit_direct
            found["分解后"] += hit_merged
            if k == 1:
                print(f"{item['question']}（依据：{'、'.join(names[e] for e in evidence)}）")
                for part in parts:
                    print(f"  小问题：{part}")
                print(f"  原问题取前 {len(direct)} 条，找到 {hit_direct} 条依据：{'、'.join(names[i] for i in direct)}")
                print(f"  分解后共 {len(merged)} 条，找到 {hit_merged} 条依据：{'、'.join(names[i] for i in merged)}")
        total = sum(len(item["evidence"]) for item in compound)
        print(f"合计：原问题找到 {found['原问题']}/{total} 条依据，分解后找到 {found['分解后']}/{total} 条\n")
