"""第四章第三节示例：在 LangChain 中实现多查询检索——让模型写出几种问法，各做一次混合检索，加权 RRF 融合后再重排。

向量库沿用第四章第一节的 09_langchain_hybrid.py（每次运行都会重建那个集合），重排沿用上一节的 10_langchain_rerank.py。
运行（在项目根目录）：uv run python code/C4/11_langchain_query.py
"""

import logging
import os

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

from importlib import import_module  # noqa: E402

from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableLambda, RunnablePassthrough  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

qt = import_module("11_query_transform")
lc_hybrid = import_module("09_langchain_hybrid")
lc_rerank = import_module("10_langchain_rerank")
fusion = qt.fusion

llm = ChatOpenAI(
    model=os.environ["MODEL_NAME"],
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    seed=42,
    reasoning_effort=os.getenv("REASONING_EFFORT") or None,  # 为空时不传这个参数
)
# 提示词沿用 11_query_transform.py；输出按行拆成列表
generate_queries = ChatPromptTemplate.from_template(qt.MULTI_QUERY) | llm | StrOutputParser() | RunnableLambda(qt.lines)


def fusion_step(retriever):
    """返回一个函数：原问题和每种问法各检索一次，用加权 RRF 融合（原问题的权重等于问法的个数），保留前 20 条。"""
    def fuse(inputs):
        queries = [inputs["question"]] + inputs["queries"]
        results = retriever.batch(queries)  # 对每个查询各调用一次检索器
        key = lambda doc: (doc.metadata["title"], doc.metadata["article"])  # noqa: E731  用（法规名，条号）标识一条条文
        docs = {key(doc): doc for result in results for doc in result}  # 同一条文在各路结果里内容相同，留哪个都一样
        weights = [len(inputs["queries"])] + [1] * len(inputs["queries"])
        fused = qt.weighted_rrf([[key(doc) for doc in result] for result in results], weights)
        return {"question": inputs["question"], "docs": [docs[k] for k in fused[:fusion.TOP_N]]}
    return fuse


if __name__ == "__main__":
    reranker = qt.cross.load_reranker()
    chunks, _, _ = qt.dist.load_corpus()
    retriever = lc_hybrid.build_vector_store(chunks).as_retriever(
        search_kwargs={"k": fusion.TOP_N, "fetch_k": fusion.TOP_N, "reranker": lc_hybrid.milvus_hybrid.RRF})
    chain = ({"question": RunnablePassthrough(), "queries": generate_queries}
             | RunnableLambda(fusion_step(retriever))
             | RunnableLambda(lc_rerank.reranking_step(reranker)))

    for question in ["国庆节加班工资是平时的几倍？", "第七十九条讲的是什么？"]:
        print(f"问题：{question}")
        for query in generate_queries.invoke(question):  # 单独调用一次，看看生成了哪些问法
            print(f"  问法：{query}")
        for doc in chain.invoke(question):
            print(f"  {doc.metadata['rerank_score']:.3f}  《{doc.metadata['title']}》{doc.metadata['article']}")
