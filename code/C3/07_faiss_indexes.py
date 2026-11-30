"""第三章第二节示例：用 FAISS 比较几种索引的建索引时间、内存、查询耗时和召回率。

数据和 07_ivf_by_hand.py 的成团数据相同：10 万个 1024 维向量，200 个查询。
运行（在项目根目录）：uv run python code/C3/07_faiss_indexes.py
"""

import time
from importlib import import_module

import faiss
import numpy as np

bf = import_module("07_brute_force")
ALL_THREADS = faiss.omp_get_max_threads()
# （FAISS 的索引描述，查询时要调的参数，要试的取值）
CONFIGS = [
    ("Flat", None, [None]),
    ("IVF1024,Flat", "nprobe", [1, 16, 64, 256]),
    ("HNSW32", "efSearch", [16, 64, 256]),
    ("IVF1024,SQ8", "nprobe", [16, 64]),
    ("IVF1024,PQ64np", "nprobe", [16, 64]),  # np：跳过一项本节用不到的附加训练（polysemous），否则建索引要多花十几秒
]


def build(spec, X):
    """按描述创建索引并放入全部向量，返回（索引，建索引秒数）。"""
    index = faiss.index_factory(X.shape[1], spec, faiss.METRIC_INNER_PRODUCT)  # 内积；向量已归一化，等于余弦相似度
    start = time.perf_counter()
    index.train(X)  # IVF 训练桶中心，SQ/PQ 训练压缩规则；Flat 和 HNSW 不需要训练，这一步什么也不做
    index.add(X)
    return index, time.perf_counter() - start


if __name__ == "__main__":
    X, Q = bf.make_dataset(100_000, "clustered")
    truth = [bf.exact_search(X, q) for q in Q]
    params = faiss.ParameterSpace()  # 用同一种写法设置不同索引的查询参数

    print(f"== 10 万个 1024 维向量（成团数据），建索引用 {ALL_THREADS} 个线程，查询用 1 个线程逐条查 ==")
    print(f"{'索引':<16}{'查询参数':<14}{'建索引':>8}{'内存':>10}{'每次查询':>10}{'召回率@10':>10}")
    for spec, name, values in CONFIGS:
        faiss.omp_set_num_threads(ALL_THREADS)
        index, build_s = build(spec, X)
        size_mb = faiss.serialize_index(index).nbytes / 2**20  # 索引写成字节后的大小，近似它占用的内存
        faiss.omp_set_num_threads(1)
        for i, value in enumerate(values):
            if name:
                params.set_index_parameter(index, name, value)
            search = lambda q: index.search(q[None], 10)[1][0]  # noqa: E731  search 一次可以查多条，这里每次只查 1 条
            recall = bf.recall_at_k([search(q) for q in Q], truth)
            ms = bf.time_per_query(search, Q)
            setting = f"{name}={value}" if name else "—"
            head = f"{spec:<16}{setting:<14}{build_s:>6.1f} s{size_mb:>7.0f} MB" if i == 0 else f"{'':<16}{setting:<14}{'':>18}"
            print(f"{head}{ms:>8.2f} ms{recall:>10.3f}")
        if spec.startswith("HNSW"):
            levels = faiss.vector_to_array(index.hnsw.levels)  # 每个向量出现在几层（从第 0 层往上数）
            layers = "，".join(f"第 {layer} 层 {(levels > layer).sum():,}" for layer in range(levels.max()))
            print(f"{'':<16}HNSW 各层的点数：{layers}")
