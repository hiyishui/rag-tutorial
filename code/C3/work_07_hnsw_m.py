"""第三章第二节练习 1 参考答案：HNSW 的 M 取 8、16、32、64 时，建索引时间、内存、查询耗时和召回率怎么变。

查询时 efSearch 固定为 64；数据和 07_faiss_indexes.py 相同。
运行（在项目根目录）：uv run python code/C3/work_07_hnsw_m.py
"""

from importlib import import_module

import faiss

bf = import_module("07_brute_force")
fi = import_module("07_faiss_indexes")

if __name__ == "__main__":
    X, Q = bf.make_dataset(100_000, "clustered")
    truth = [bf.exact_search(X, q) for q in Q]
    print(f"{'M':>3}{'建索引':>8}{'内存':>10}{'比 Flat 多出':>12}{'每次查询':>10}{'召回率@10':>10}")
    for m in [8, 16, 32, 64]:
        faiss.omp_set_num_threads(fi.ALL_THREADS)
        index, build_s = fi.build(f"HNSW{m}", X)
        size_mb = faiss.serialize_index(index).nbytes / 2**20
        faiss.omp_set_num_threads(1)
        index.hnsw.efSearch = 64
        search = lambda q: index.search(q[None], 10)[1][0]  # noqa: E731
        recall = bf.recall_at_k([search(q) for q in Q], truth)
        extra = (size_mb - X.nbytes / 2**20) * 2**20 / len(X)  # 平均每个向量多占的字节数
        print(f"{m:>3}{build_s:>6.1f} s{size_mb:>7.0f} MB{extra:>9.0f} 字节{bf.time_per_query(search, Q):>8.2f} ms{recall:>10.3f}")
