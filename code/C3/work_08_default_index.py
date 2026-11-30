"""第三章第三节练习 1 参考答案：LangChain 不指定索引参数时，分数变成了什么？

同样的 141 条法条分别建两个集合：一个用默认索引参数，一个指定 FLAT + COSINE，比较同一个问题的前 3 名。
运行（在项目根目录）：uv run python code/C3/work_08_default_index.py
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

from importlib import import_module

from langchain_milvus import Milvus
from pymilvus import DataType

lc = import_module("08_langchain_milvus")
NULLABLE = {"chapter": {"dtype": DataType.VARCHAR, "kwargs": {"max_length": 500, "nullable": True}}}

if __name__ == "__main__":
    chunks, items, gold = lc.dist.load_corpus()
    common = {"connection_args": {"uri": str(lc.build.DB)}, "metadata_schema": NULLABLE, "drop_old": True}
    default = Milvus.from_documents(chunks, lc.embeddings, collection_name="laws_default", **common)
    cosine = Milvus.from_documents(chunks, lc.embeddings, collection_name="laws_cosine",
                                   index_params={"index_type": "FLAT", "metric_type": "COSINE"}, **common)
    index = default.client.describe_index("laws_default", "vector")
    print(f"默认参数建出的索引：{index['index_type']}，度量方式 {index['metric_type']}")

    question = items[0]["question"]
    print(f"问题：{question}")
    print(f"{'默认参数的分数':>10}{'余弦相似度':>10}{'2 - 2 × 余弦':>12}  条文")
    for (doc, l2), (doc2, cos) in zip(default.similarity_search_with_score(question, k=3),
                                      cosine.similarity_search_with_score(question, k=3)):
        assert doc.metadata["article"] == doc2.metadata["article"]  # 两种方式的排序相同
        print(f"{l2:>14.4f}{cos:>14.4f}{2 - 2 * cos:>14.4f}  《{doc.metadata['title']}》{doc.metadata['article']}")
