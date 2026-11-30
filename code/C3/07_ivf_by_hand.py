"""第三章第二节示例：手写一个 IVF 索引——先用 k-means 把向量分到 1024 个桶里，查询时只扫最近的几个桶。

在“成团数据”和“随机数据”上各跑一遍，比较扫描比例、召回率和耗时。
运行（在项目根目录）：uv run python code/C3/07_ivf_by_hand.py
"""

import time
from importlib import import_module

import numpy as np

bf = import_module("07_brute_force")
N, NLIST, ITERS = 100_000, 1024, 10  # 向量个数、桶数、k-means 迭代轮数


def kmeans(X, nlist, iters, seed=0):
    """k-means：随机挑 nlist 个向量当中心，然后反复做两件事：每个向量归到最相似的中心，中心挪到组内的平均位置。"""
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), nlist, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(X @ centers.T, axis=1)
        for c in range(nlist):
            members = X[assign == c]
            if len(members):  # 没有分到向量的中心保持不动
                centers[c] = members.mean(axis=0)
        centers = bf.normalize(centers)
    return centers


def build_ivf(X):
    centers = kmeans(X, NLIST, ITERS)
    assign = np.argmax(X @ centers.T, axis=1)  # 每个向量最终放进哪个桶
    order = np.argsort(assign, kind="stable")  # 按桶号排序，同一个桶的向量排在一起
    bounds = np.searchsorted(assign[order], np.arange(NLIST + 1))  # 第 c 个桶是 order[bounds[c]:bounds[c + 1]]
    return {"centers": centers, "assign": assign, "order": order, "bounds": bounds, "vectors": X[order]}


def ivf_search(index, q, nprobe, k=10):
    """返回（前 k 名的下标，这次实际比较了多少个向量）。"""
    b = index["bounds"]
    cells = bf.top_k(index["centers"] @ q, nprobe)  # 第 1 步：只和 1024 个中心比，挑出最相似的 nprobe 个桶
    ids = np.concatenate([index["order"][b[c]:b[c + 1]] for c in cells])
    scores = np.concatenate([index["vectors"][b[c]:b[c + 1]] @ q for c in cells])  # 第 2 步：只和这些桶里的向量比
    return ids[bf.top_k(scores, k)], len(ids)


if __name__ == "__main__":
    for kind, name in [("clustered", "成团数据"), ("random", "随机数据")]:
        X, Q = bf.make_dataset(N, kind)
        truth = [bf.exact_search(X, q) for q in Q]
        exact_ms = bf.time_per_query(lambda q: bf.exact_search(X, q), Q)
        start = time.perf_counter()
        index = build_ivf(X)
        build_s = time.perf_counter() - start
        sizes = np.diff(index["bounds"])
        cells_of_truth = np.mean([len(set(index["assign"][t])) for t in truth])
        ranked = -np.sort(-(Q @ X.T), axis=1)  # 每个查询和全部库向量的相似度，从高到低排
        by_rank = "，".join(f"第 {r} 名 {ranked[:, r - 1].mean():.3f}" for r in [1, 10, 100, 1000])

        print(f"== {name}：{N:,} 个向量，暴力检索每次 {exact_ms:.2f} ms ==")
        print(f"查询与库向量的相似度（200 个查询的平均）：{by_rank}")
        print(f"k-means 分成 {NLIST} 个桶，用时 {build_s:.1f} s；每个桶的向量个数：最少 {sizes.min()}，"
              f"中位数 {np.median(sizes):.0f}，最多 {sizes.max()}")
        print(f"暴力检索找出的前 10 名，平均分散在 {cells_of_truth:.1f} 个桶里")
        print(f"{'nprobe':>6}  {'扫描比例':>6}  {'召回率@10':>8}  {'每次查询':>8}")
        for nprobe in [1, 4, 16, 64]:
            results = [ivf_search(index, q, nprobe) for q in Q]
            scanned = np.mean([n for _, n in results]) / N
            recall = bf.recall_at_k([ids for ids, _ in results], truth)
            ms = bf.time_per_query(lambda q: ivf_search(index, q, nprobe), Q)
            print(f"{nprobe:>6}  {scanned:>9.2%}  {recall:>11.3f}  {ms:>8.2f} ms")
        print()
