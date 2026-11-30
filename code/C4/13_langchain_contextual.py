"""第四章第五节示例：在 LangChain 中做上下文增强——建库前给每个 Document 的正文加上法规名和章名。

向量库沿用第四章第一节的 09_langchain_hybrid.py（每次运行都会重建那个集合），重排沿用第四章第二节的 10_langchain_rerank.py。
先用原文建库，再用加了上下文的文字建库，比较同样几个问题重排后的第 1 名。
运行（在项目根目录）：uv run python code/C4/13_langchain_contextual.py
"""

import logging
import os

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

from importlib import import_module  # noqa: E402

from langchain_core.documents import Document  # noqa: E402
from langchain_core.runnables import RunnableLambda, RunnablePassthrough  # noqa: E402

cc = import_module("13_contextual_chunks")
lc_hybrid = import_module("09_langchain_hybrid")
lc_rerank = import_module("10_langchain_rerank")
fusion = cc.fusion
QUESTIONS = ["年休假条例里，工作多久才能休带薪年假？", "劳动法里，工资应当多久发一次？", "公司可以用购物卡代替工资发放吗？"]


def contextual_documents(chunks):
    """复制一份条文块：正文前面加上法规名和章名，元数据不变。"""
    return [Document(page_content=cc.with_context(c), metadata=c.metadata) for c in chunks]


if __name__ == "__main__":
    reranker = cc.cross.load_reranker()
    chunks, _, _ = cc.dist.load_corpus()
    for label, docs in [("原文", chunks), ("加上下文", contextual_documents(chunks))]:
        retriever = lc_hybrid.build_vector_store(docs).as_retriever(
            search_kwargs={"k": fusion.TOP_N, "fetch_k": fusion.TOP_N, "reranker": lc_hybrid.milvus_hybrid.RRF})
        chain = {"question": RunnablePassthrough(), "docs": retriever} | RunnableLambda(lc_rerank.reranking_step(reranker, top_k=1))
        print(f"== {label}建库，重排后的第 1 名 ==")
        for question in QUESTIONS:
            doc = chain.invoke(question)[0]
            print(f"{question}\n  {doc.metadata['rerank_score']:.3f}  《{doc.metadata['title']}》{doc.metadata['article']}")
