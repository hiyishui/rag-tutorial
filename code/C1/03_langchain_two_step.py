"""第一章第三节示例：用 LangChain 实现两步式 RAG（先检索、后生成），与上一节的手写版对照。

运行（在项目根目录）：uv run python code/C1/03_langchain_two_step.py
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

ROOT = Path(__file__).resolve().parents[2]  # code/C1/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
load_dotenv(ROOT / ".env")

LAWS = ["labor_law.txt", "overage_workers_rules.txt", "paid_leave_regulation.txt"]
ARTICLE = re.compile(r"^(第[一二三四五六七八九十百零]+条)")
HEADING = re.compile(r"^第[一二三四五六七八九十百零]+[章节]")
TOP_K = 3
QUESTIONS = [
    "加班费怎么算？",
    "我退休后被原单位返聘，加班有加班费吗？",
    "我工作满 5 年了，每年能休几天年假？",
]
SYSTEM = (
    "你是劳动法问答助手。只依据<资料>中的法条回答，每个结论后用【《法规名》第X条】注明依据；"
    "资料中找不到依据时，回答“资料中没有找到依据”。"
)

# 生成模型和嵌入模型都通过 OpenAI 兼容接口调用，读取的 .env 配置与前两节相同
llm = ChatOpenAI(
    model=os.environ["MODEL_NAME"],
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    seed=42,
    reasoning_effort=os.getenv("REASONING_EFFORT") or None,  # 为空时不传这个参数
)
embeddings = OpenAIEmbeddings(
    model=os.environ["EMBEDDING_MODEL"],
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
    check_embedding_ctx_length=False,  # 直接发送文字；默认会先把文字切成 token 编号再发，Ollama 不接受
)


def load_documents() -> list[Document]:
    """加载与切分：仍按“条”切块，每块包装成 Document，法规名和条号放进 metadata。"""
    docs = []
    for name in LAWS:
        lines = (DATA / name).read_text(encoding="utf-8").splitlines()
        for line in lines[2:]:
            if m := ARTICLE.match(line):
                docs.append(Document(page_content=line, metadata={"law": lines[0], "article": m.group(1)}))
            elif docs and line and not HEADING.match(line):
                docs[-1].page_content += "\n" + line
    return docs


def build_vector_store() -> InMemoryVectorStore:
    """建库：InMemoryVectorStore 把向量存在内存里，检索时逐一计算余弦相似度。"""
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(load_documents())
    return vector_store


def format_docs(docs: list[Document]) -> str:
    """把检索到的 Document 拼成资料文本，每条前面加上法规名。"""
    return "\n\n".join(doc.metadata["law"] + doc.page_content for doc in docs)


prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "<资料>\n{context}\n</资料>\n\n问题：{question}")]
)

if __name__ == "__main__":
    vector_store = build_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    # 两步式链：问题 → 检索并格式化成资料 → 填进提示词 → 模型生成 → 取出文本
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    for question in QUESTIONS:
        print(f"\n【问题】{question}")
        # 单独再检索一次，只为打印相似度分数，方便和上一节的手写版对照
        for doc, score in vector_store.similarity_search_with_score(question, k=TOP_K):
            print(f"【检索】{score:.3f}  {doc.metadata['law']}{doc.metadata['article']}")
        print(f"【回答】{rag_chain.invoke(question)}")
