"""第三章第二节练习 3 参考答案：先用 PQ 粗筛出一批候选，再用原始向量精确算分、重新排序。

数据和 07_faiss_indexes.py 相同，nprobe 固定为 64。
运行（在项目根目录）：uv run python code/C3/work_07_pq_rerank.py
"""

from importlib import import_module

import faiss
import numpy as np

bf = import_module("07_brute_force")
fi = import_module("07_faiss_indexes")


def pq_then_rerank(index, X, q, n_candidates, k=10):
    """PQ 索引先取 n_candidates 个候选，再用原始向量 X 给它们重新算分，取前 k 个。"""
    candidates = index.search(q[None], n_candidates)[1][0]
    candidates = candidates[candidates >= 0]  # 候选不够时，FAISS 用 -1 补位
    return candidates[bf.top_k(X[candidates] @ q, k)]


if __name__ == "__main__":
    X, Q = bf.make_dataset(100_000, "clustered")
    truth = [bf.exact_search(X, q) for q in Q]
    pq, _ = fi.build("IVF1024,PQ64np", X)
    flat_ivf, _ = fi.build("IVF1024,Flat", X)
    refine, _ = fi.build("IVF1024,PQ64np,RFlat", X)  # RFlat：FAISS 自带的重排，索引里另存一份原始向量
    faiss.omp_set_num_threads(1)
    for index in (pq, flat_ivf, refine):
        faiss.extract_index_ivf(index).nprobe = 64
    refine.k_factor = 5  # 先取 5 × 10 = 50 个候选，再用原始向量重排

    centers = [faiss.extract_index_ivf(i).quantizer.reconstruct_n(0, 1024) for i in (pq, flat_ivf)]
    print(f"两个索引的 1024 个桶中心完全相同：{np.array_equal(*centers)}")
    flat_found = [flat_ivf.search(q[None], 10)[1][0] for q in Q]
    print(f"对照：IVF1024,Flat 不压缩，召回率@10 = {bf.recall_at_k(flat_found, truth):.3f}\n")

    print(f"{'PQ 取几个候选':>12}{'召回率@10':>10}{'每次查询':>10}")
    for n in [10, 20, 50, 100, 200]:
        found = [pq_then_rerank(pq, X, q, n) for q in Q]
        ms = bf.time_per_query(lambda q: pq_then_rerank(pq, X, q, n), Q)
        print(f"{n:>14}{bf.recall_at_k(found, truth):>12.3f}{ms:>8.2f} ms")

    found = [refine.search(q[None], 10)[1][0] for q in Q]
    size_mb = faiss.serialize_index(refine).nbytes / 2**20
    print(f"\nFAISS 自带的写法 IVF1024,PQ64np,RFlat（50 个候选）：召回率@10 = {bf.recall_at_k(found, truth):.3f}，"
          f"索引大小 {size_mb:.0f} MB")
