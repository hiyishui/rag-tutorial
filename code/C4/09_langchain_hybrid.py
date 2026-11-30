"""第四章第一节示例：在 LangChain 中做混合检索——Milvus 向量库同时建稠密向量和 BM25 两路，用 RRF 融合。

和 09_milvus_hybrid.py 共用 data/C4/hybrid.db，写进另一个集合 laws_langchain_hybrid，每次运行都重建这个集合。
运行（在项目根目录）：uv run python code/C4/09_langchain_hybrid.py
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

from importlib import import_module

from langchain_milvus import BM25BuiltInFunction, Milvus
from pymilvus import DataType

milvus_hybrid = import_module("09_milvus_hybrid")
fusion = milvus_hybrid.fusion
embeddings = import_module("08_langchain_milvus").embeddings  # 第三章第三节的 OpenAIEmbeddings


def build_vector_store(chunks):
    """建一个同时有稠密向量和 BM25 两路的 LangChain 向量库（每次重建集合）。"""
    vector_store = Milvus.from_documents(
        chunks,
        embeddings,
        builtin_function=BM25BuiltInFunction(analyzer_params={"tokenizer": "jieba"}),  # 由 Milvus 分词、算 BM25
        vector_field=["dense", "sparse"],  # 第一个字段放 embeddings 生成的向量，第二个放 BM25 函数的输出
        index_params=[{"index_type": "FLAT", "metric_type": "COSINE"},
                      {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"}],
        # 检索参数也要写明：不写时，稀疏字段默认用 {"metric_type": "IP", "params": {"drop_ratio_build": 0.2}}，Milvus Lite 会报错
        search_params=[{"metric_type": "COSINE", "params": {}}, {"metric_type": "BM25", "params": {}}],
        metadata_schema={"chapter": {"dtype": DataType.VARCHAR, "kwargs": {"max_length": 500, "nullable": True}}},
        collection_name="laws_langchain_hybrid",
        connection_args={"uri": str(milvus_hybrid.DB)},
        drop_old=True,
    )
    return vector_store


if __name__ == "__main__":
    chunks, items, gold = fusion.dist.load_corpus()
    vector_store = build_vector_store(chunks)
    for question in ["周末加班没有调休，加班费怎么算？", "第七十九条讲的是什么？"]:
        docs = vector_store.similarity_search(question, k=3, fetch_k=fusion.TOP_N, reranker=milvus_hybrid.RRF)
        print(f"问题：{question}")
        for doc in docs:
            print(f"  《{doc.metadata['title']}》{doc.metadata['article']}")
