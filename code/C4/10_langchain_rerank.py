"""第四章第二节示例：在 LangChain 中加上重排序——混合检索取 20 条，交叉编码器重排后保留前 3 条。

向量库沿用上一节的 09_langchain_hybrid.py（每次运行都会重建那个集合）。
运行（在项目根目录）：uv run python code/C4/10_langchain_rerank.py
"""

import logging
import os

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

from importlib import import_module  # noqa: E402

from langchain_core.runnables import RunnableLambda, RunnablePassthrough  # noqa: E402

cross = import_module("10_cross_encoder")
lc_hybrid = import_module("09_langchain_hybrid")
fusion = cross.fusion


def reranking_step(reranker, top_k=3):
    """返回一个函数：输入 {"question": 问题, "docs": 候选 Document 列表}，按重排分数保留前 top_k 条。"""
    def rerank_documents(inputs):
        docs = inputs["docs"]
        order, scores = cross.rerank(reranker, inputs["question"], [d.page_content for d in docs])
        for j in order[:top_k]:
            docs[j].metadata["rerank_score"] = float(scores[j])  # 分数记进 metadata，后面的环节可以用
        return [docs[j] for j in order[:top_k]]
    return rerank_documents


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = fusion.dist.load_corpus()
    retriever = lc_hybrid.build_vector_store(chunks).as_retriever(
        search_kwargs={"k": fusion.TOP_N, "fetch_k": fusion.TOP_N, "reranker": lc_hybrid.milvus_hybrid.RRF})
    chain = {"question": RunnablePassthrough(), "docs": retriever} | RunnableLambda(reranking_step(reranker))

    for question in ["周末加班没有调休，加班费怎么算？", "第七十九条讲的是什么？"]:
        print(f"问题：{question}")
        for doc in chain.invoke(question):
            print(f"  {doc.metadata['rerank_score']:.3f}  《{doc.metadata['title']}》{doc.metadata['article']}")
