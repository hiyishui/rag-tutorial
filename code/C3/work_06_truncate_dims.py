"""第三章第一节练习 3 参考答案：只保留 bge-m3 向量的前 d 维（再重新归一化），检索结果怎么变。

运行（在项目根目录）：uv run python code/C3/work_06_truncate_dims.py
"""

from importlib import import_module

import numpy as np

basics = import_module("06_embedding_basics")
dist = import_module("06_score_distribution")
models = import_module("06_compare_models")

if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    q = basics.normalize(basics.embed([item["question"] for item in items]))
    d = basics.normalize(basics.embed([c.page_content for c in chunks]))
    full = q @ d.T
    full_top10 = [set(np.argsort(-row)[:10]) for row in full]
    print(f"{'维数':>4}{'前 3 名命中':>9}{'第 1 名命中':>9}{'前 10 名与完整向量的重合率':>18}{'800 条向量占用':>12}")
    for dims in [1024, 512, 256, 128, 64]:
        scores = basics.normalize(q[:, :dims]) @ basics.normalize(d[:, :dims]).T
        rank = models.ranks(scores, gold)
        overlap = np.mean([len(set(np.argsort(-row)[:10]) & top) / 10 for row, top in zip(scores, full_top10)])
        size_kb = 800 * dims * 4 / 1024  # 每个数按 float32 存，占 4 字节
        print(f"{dims:>5}{sum(r <= 3 for r in rank):>10}{sum(r == 1 for r in rank):>11}{overlap:>22.2f}{size_kb:>14.0f} KB")
