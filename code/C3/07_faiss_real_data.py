"""第三章第二节示例：把真实的法条向量放进 FAISS 检索，并比较“问题变成向量”和“检索”各花多少时间。

数据沿用第三章第一节：三部法规按条切成的 141 块，16 个问题；向量由 bge-m3 生成，需要 Ollama 正在运行。
运行（在项目根目录）：uv run python code/C3/07_faiss_real_data.py
"""

import time
from importlib import import_module

import faiss
import numpy as np

bf = import_module("07_brute_force")
dist = import_module("06_score_distribution")
basics = dist.basics

if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    X = basics.normalize(basics.embed([c.page_content for c in chunks])).astype(np.float32)  # FAISS 只接受 float32
    flat = faiss.IndexFlatIP(X.shape[1])  # 暴力检索，按内积从大到小排
    flat.add(X)
    hnsw = faiss.IndexHNSWFlat(X.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.add(X)
    faiss.omp_set_num_threads(1)
    print(f"== 1. FAISS 索引里有 {flat.ntotal} 个向量，每个 {flat.d} 维 ==")

    queries, embed_ms = [], []
    for item in items:  # 和真实问答一样，一次只把一个问题变成向量
        start = time.perf_counter()
        queries.append(basics.normalize(basics.embed([item["question"]])).astype(np.float32)[0])
        embed_ms.append((time.perf_counter() - start) * 1000)

    scores, ids = flat.search(queries[0][None], 3)  # 返回两个形状为（查询数，k）的数组：分数和下标
    print(f"\n== 2. 第 1 题：{items[0]['question']} ==")
    for rank, (score, i) in enumerate(zip(scores[0], ids[0]), 1):
        chunk = chunks[i]
        mark = "  ← 正确条文" if i == gold[0] else ""
        print(f"{rank}. {score:.3f}  《{chunk.metadata['title']}》{chunk.page_content[:20]}…{mark}")

    flat_top5 = [flat.search(q[None], 5)[1][0] for q in queries]
    hnsw_top5 = [hnsw.search(q[None], 5)[1][0] for q in queries]
    same = sum(list(a) == list(b) for a, b in zip(flat_top5, hnsw_top5))
    hits = sum(g in top for g, top in zip(gold, flat_top5))
    print(f"\n== 3. {len(items)} 个问题汇总 ==")
    print(f"HNSW 与 Flat 的前 5 名完全相同：{same}/{len(items)}；正确条文进入前 5 名：{hits}/{len(items)}")
    flat_ms = bf.time_per_query(lambda q: flat.search(q[None], 5), queries)
    hnsw_ms = bf.time_per_query(lambda q: hnsw.search(q[None], 5), queries)
    print(f"平均每次：问题变成向量 {np.mean(embed_ms):.1f} ms，Flat 检索 {flat_ms:.3f} ms，HNSW 检索 {hnsw_ms:.3f} ms")
