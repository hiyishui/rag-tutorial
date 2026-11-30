"""第三章第一节示例：嵌入模型分不清什么——否定、数字、条号。

运行（在项目根目录）：uv run python code/C3/06_limits.py
"""

from importlib import import_module

import numpy as np

basics = import_module("06_embedding_basics")
dist = import_module("06_score_distribution")
PAIRS = [
    ("同义改写", "加班费怎么算？", "延长工作时间的工资报酬标准是什么？"),
    ("否定", "用人单位应当支付加班费。", "用人单位不应当支付加班费。"),
    ("数字", "工作满10年，年休假10天。", "工作满20年，年休假15天。"),
    ("条号", "依据《劳动法》第四十四条。", "依据《劳动法》第四十五条。"),
    ("主题无关", "加班费怎么算？", "女职工生育享受不少于九十天的产假。"),
]
QUERIES = ["第四十五条是怎么规定的？", "劳动法第四十五条"]


def label(chunk):
    return f"《{chunk.metadata['title'].removeprefix('中华人民共和国')}》{chunk.metadata['article']}"


if __name__ == "__main__":
    print("== 1. 两句话的相似度 ==")
    for kind, a, b in PAIRS:
        va, vb = basics.normalize(basics.embed([a, b]))
        print(f"{kind:<6}{va @ vb:.3f}  {a} | {b}")

    print("\n== 2. 按条号提问：能找到《劳动法》第四十五条吗 ==")
    chunks, _, _ = dist.load_corpus()
    vectors = basics.normalize(basics.embed([c.page_content for c in chunks]))
    target = next(i for i, c in enumerate(chunks)
                  if c.metadata["title"] == "中华人民共和国劳动法" and c.metadata["article"] == "第四十五条")
    for query in QUERIES:
        scores = vectors @ basics.normalize(basics.embed([query]))[0]
        order = [int(i) for i in np.argsort(-scores)]
        print(f"问题：{query}")
        print(f"  前 3 名：{'、'.join(f'{label(chunks[i])}（{scores[i]:.3f}）' for i in order[:3])}")
        print(f"  《劳动法》第四十五条排第 {order.index(target) + 1} 名（{scores[target]:.3f}）：{chunks[target].page_content[:22]}…")
