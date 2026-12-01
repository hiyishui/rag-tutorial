"""第八章第三节练习 1 参考答案：“劳动法什么时候开始施行？”带了出处，BM25 为什么还是排出了劳动合同法第九十七条？

按第四章第一节的公式（统计量取索引里全部 807 条检索文字），拆开看问题里每个词给两条记录各贡献多少分，
再和 Milvus 返回的分数对照。要先运行过 main.py build-index。
运行（在 code/project/ 目录下）：uv run python exercises/work_22_bm25_terms.py
"""

import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import jieba  # noqa: E402

from modules import index_construction as ic  # noqa: E402

K1, B = 1.5, 0.75  # Milvus Lite 3.2.2 的默认值（第四章第一节）
QUESTION = "劳动法什么时候开始施行？"
TARGETS = ["劳动法第一百零七条", "劳动合同法第九十七条"]


def tokenize(text):
    """与 Milvus Lite 的 jieba 分词器相同：搜索模式，去掉空白，英文转小写（第四章第一节）。"""
    return [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip()]


if __name__ == "__main__":
    records = ic.load_records()
    docs = {r["id"]: Counter(tokenize(ic.search_text(r))) for r in records}
    avgdl = sum(sum(d.values()) for d in docs.values()) / len(docs)
    df = Counter(term for d in docs.values() for term in d)
    query = Counter(tokenize(QUESTION))
    print(f"问题分词：{' / '.join(tokenize(QUESTION))}")

    client = ic.open_client()
    hits = client.search(ic.COLLECTION, data=[QUESTION], anns_field="sparse", limit=len(records), output_fields=["id"])[0]
    milvus = {h["id"]: (rank, h["distance"]) for rank, h in enumerate(hits, 1)}
    for target in TARGETS:
        d, dl = docs[target], sum(docs[target].values())
        print(f"\n{target}（共 {dl} 个词；Milvus：第 {milvus[target][0]} 名，分数 {milvus[target][1]:.2f}）")
        total = 0.0
        for term, count in query.items():
            if term in d:
                idf = math.log((len(docs) - df[term] + 0.5) / (df[term] + 0.5) + 1)
                score = count * idf * d[term] * (K1 + 1) / (d[term] + K1 * (1 - B + B * dl / avgdl))
                total += score
                print(f"  {term}：在这条里出现 {d[term]} 次，{df[term]} 条记录里有它，IDF {idf:.2f}，得分 {score:.2f}")
        print(f"  合计 {total:.2f}")
