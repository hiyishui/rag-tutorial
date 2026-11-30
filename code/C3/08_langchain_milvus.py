"""第三章第三节示例：在 LangChain 中使用 Milvus——把法条写进 Milvus 向量库，再当作检索器使用。

和 08_milvus_build.py 共用 data/C3/laws.db，但写进另一个集合 laws_langchain，每次运行都重建这个集合。
运行（在项目根目录）：uv run python code/C3/08_langchain_milvus.py
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见 08_milvus_build.py

from importlib import import_module

from langchain_milvus import Milvus
from langchain_openai import OpenAIEmbeddings
from pymilvus import DataType

build = import_module("08_milvus_build")
dist = build.dist

embeddings = OpenAIEmbeddings(  # 和第一章第三节相同的写法
    model=os.environ["EMBEDDING_MODEL"],
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
    check_embedding_ctx_length=False,
)

if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()  # 141 个 Document，metadata 里有 title、source、chapter、article
    vector_store = Milvus.from_documents(
        chunks,
        embeddings,
        collection_name="laws_langchain",
        connection_args={"uri": str(build.DB)},
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},  # 不写时默认是 AUTOINDEX + L2
        # 字段按第一条 Document 的 metadata 自动生成；chapter 有的是 None，要声明为允许为空
        metadata_schema={"chapter": {"dtype": DataType.VARCHAR, "kwargs": {"max_length": 500, "nullable": True}}},
        drop_old=True,  # 集合已存在时先删掉，保证每次运行结果相同
    )
    fields = [f["name"] for f in vector_store.client.describe_collection("laws_langchain")["fields"]]
    print(f"== 1. LangChain 自动生成的字段：{fields} ==")

    question = items[0]["question"]
    print(f"\n== 2. similarity_search_with_score：{question} ==")
    for doc, score in vector_store.similarity_search_with_score(question, k=3):
        print(f"  {score:.3f}  《{doc.metadata['title']}》{doc.metadata['article']}")

    question = "年假没休，公司要怎么补偿？"
    retriever = vector_store.as_retriever(search_kwargs={"k": 3, "expr": 'title == "中华人民共和国劳动法"'})
    print(f"\n== 3. 当作检索器，只在《劳动法》里找：{question} ==")
    for doc in retriever.invoke(question):
        print(f"  《{doc.metadata['title']}》{doc.metadata['article']}：{doc.page_content[:25]}…".replace("\n", "⏎"))
