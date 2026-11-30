"""第二章第二节代码实践：加载 → 按条切分并核对 → 建库 → 检索，检索结果用元数据标出法规名、章节和条号。

加载用第一节的 GovHtmlLoader（网页版《超龄规定》）和本节的 load_c1_law（第一章的两部法规），
切分用 05_split_by_article.py 的 split_law，建库方式与第一章第三节相同。
运行（在项目根目录）：uv run python code/C2/05_chunk_pipeline.py
"""

import os
from importlib import import_module

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

why = import_module("05_why_chunk")  # 导入时会读取 .env
by_article = import_module("05_split_by_article")
loaders = import_module("04_loaders")
QUESTIONS = ["我退休后被原单位返聘，加班有加班费吗？", "国庆节加班工资是平时的几倍？"]

embeddings = OpenAIEmbeddings(
    model=os.environ["EMBEDDING_MODEL"],
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
    check_embedding_ctx_length=False,  # 原因见第一章第三节
)


def cite(doc):
    """用元数据拼出出处，例如：《中华人民共和国劳动法》第四十四条（第四章 工作时间和休息休假）。"""
    chapter = f"（{doc.metadata['chapter']}）" if doc.metadata["chapter"] else ""
    return f"《{doc.metadata['title']}》{doc.metadata['article']}{chapter}"


if __name__ == "__main__":
    print("== 1. 加载与切分 ==")
    documents = [
        by_article.load_c1_law("labor_law.txt"),
        by_article.load_c1_law("paid_leave_regulation.txt"),
        next(loaders.GovHtmlLoader().lazy_load()),
    ]
    chunks = []
    for doc in documents:
        parts = by_article.split_law(doc)
        if not by_article.numbers_ok(parts):  # 核对不通过就停下，不带着错误的切分结果建库
            raise ValueError(f"《{doc.metadata['title']}》切分后条号不连续，请检查")
        chunks += parts
        print(f"《{doc.metadata['title']}》：{len(parts)} 块，来源 {doc.metadata['source']}")

    print("\n== 2. 建库 ==")
    store = InMemoryVectorStore(embeddings)
    ids = store.add_documents(chunks)
    print(f"写入 {len(ids)} 块；每块的 metadata 字段：{sorted(chunks[-1].metadata)}")

    print("\n== 3. 检索，用元数据标出处 ==")
    for question in QUESTIONS:
        print(f"问题：{question}")
        for doc, score in store.similarity_search_with_score(question, k=3):
            print(f"  {score:.3f}  {cite(doc)}：{doc.page_content[:24]}…".replace("\n", "⏎"))
