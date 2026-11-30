"""第三章第二节示例：暴力检索——查询和每个向量都比一遍，耗时和内存随向量个数线性增长。

本文件还提供本节其他脚本共用的函数：生成测试向量、精确检索、计算召回率、计时。
运行（在项目根目录）：uv run python code/C3/07_brute_force.py
最大的一组有 50 万个向量，运行时最多占用约 5 GB 内存。
"""

import time

import numpy as np

D = 1024  # 和 bge-m3 的向量维数相同
N_TOPICS, SPREAD = 5000, 1.5  # 成团数据：话题中心的个数；噪声长度是中心长度的几倍


def normalize(x):
    """把每行除以它自己的长度，长度变成 1；之后点积就是余弦相似度。"""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_dataset(n, kind="clustered", n_queries=200, seed=0):
    """生成 n 个库向量和 n_queries 个查询向量，都已归一化，类型是 float32（每个数 4 字节）。

    random：每个向量的方向完全随机，没有任何结构。
    clustered：先随机定 5000 个“话题中心”，每个向量 = 随机挑一个中心 + 随机噪声，
    模拟真实语料里“同一话题的文本彼此靠近”。查询也这样生成，不在库里。
    """
    rng = np.random.default_rng(seed)
    if kind == "random":
        return (normalize(rng.standard_normal((n, D), dtype=np.float32)),
                normalize(rng.standard_normal((n_queries, D), dtype=np.float32)))
    centers = normalize(rng.standard_normal((N_TOPICS, D), dtype=np.float32))

    def sample(m):
        topic = rng.integers(0, N_TOPICS, m)
        noise = rng.standard_normal((m, D), dtype=np.float32) / D**0.5  # 除以 √D 后，噪声的长度约为 1
        return normalize(centers[topic] + SPREAD * noise)

    return sample(n), sample(n_queries)


def top_k(scores, k=10):
    """分数最高的 k 个下标，从高到低。先用 argpartition 挑出前 k 个，只给这 k 个排序，比整体排序快。"""
    idx = np.argpartition(-scores, k)[:k] if len(scores) > k else np.arange(len(scores))
    return idx[np.argsort(-scores[idx])]


def exact_search(X, q, k=10):
    """暴力检索：q 和 X 的每一行各算一次点积，取最高的 k 个。结果是精确的。"""
    return top_k(X @ q, k)


def recall_at_k(found, truth):
    """召回率@k：近似检索返回的 k 个结果里，平均有多大比例也在精确检索的前 k 名里。"""
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def time_per_query(search, queries):
    """逐条查询，返回平均每条的毫秒数。先查一次预热，不计入。"""
    search(queries[0])
    start = time.perf_counter()
    for q in queries:
        search(q)
    return (time.perf_counter() - start) / len(queries) * 1000


if __name__ == "__main__":
    print("== 1. 暴力检索：实测（200 个查询的平均）==")
    print(f"{'向量个数':>10}  {'向量占用内存':>10}  {'每次查询':>8}")
    for n in [1_000, 10_000, 100_000, 500_000]:
        X, Q = make_dataset(n, kind="random")  # 暴力检索的耗时和数据分布无关，用随机数据即可
        ms = time_per_query(lambda q: exact_search(X, q), Q)
        print(f"{n:>12,}  {X.nbytes / 2**20:>12,.0f} MB  {ms:>8.2f} ms")
    per_vector_ms = ms / n

    print("\n== 2. 按 50 万的结果线性外推 ==")
    for n in [1_000_000, 10_000_000]:
        print(f"{n:>12,}  {n * D * 4 / 2**20:>12,.0f} MB  {per_vector_ms * n:>8.1f} ms")
