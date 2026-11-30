"""第四章第四节示例：在 LangChain 中实现路由——结构化输出判断类别，RunnableLambda 按类别把问题交给不同的处理链。

三条处理链：按条号直达（Milvus 过滤查询）、Text2SQL（法规信息表）、混合检索 + 重排（可按法规过滤）。
运行（在项目根目录）：uv run python code/C4/12_langchain_router.py
"""

import os
from importlib import import_module
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

qc = import_module("12_query_construction")
router_module = import_module("12_router")
t2s = import_module("12_text2sql")

llm = ChatOpenAI(
    model=os.environ["MODEL_NAME"],
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    seed=42,
    reasoning_effort=os.getenv("REASONING_EFFORT") or None,  # 为空时不传这个参数
)


class Route(BaseModel):
    """问题的类别。"""

    route: Literal["article", "meta", "search"] = Field(description="article：问写明了条号的某一条；meta：问法规本身的信息；search：问法规里规定了什么")


# 沿用 12_router.py 的提示词，去掉“判断限定的法规”那部分：法规名由简称表识别，不让大模型猜
prompt = ChatPromptTemplate.from_template(router_module.ROUTE_PROMPT.split("另外判断")[0] + "\n问题：{question}")
classify = prompt | llm.with_structured_output(Route, method="json_schema")


def build_chains():
    """三条处理链，输入都是问题字符串，输出都是几行文字。"""
    chunks, _, _ = qc.dist.load_corpus()
    client, reranker, conn = qc.build(chunks), qc.cross.load_reranker(), t2s.load_db()

    def by_article(question):
        law, number, _ = qc.parse_article(question)
        return [f"《{row['law']}》{row['article']}" for row in qc.lookup(client, number, law)]

    def by_sql(question):
        sql = t2s.to_sql(question)
        return [f"SQL：{sql}", f"结果：{t2s.run_sql(conn, sql)}"]

    def by_search(question):
        hits = qc.search_and_rerank(client, reranker, question, qc.find_law(question))
        return [f"{score:.3f}  {doc_id}" for doc_id, score in hits[:3]]

    return RunnableLambda(by_article), RunnableLambda(by_sql), RunnableLambda(by_search)


if __name__ == "__main__":
    article_chain, sql_chain, search_chain = build_chains()

    def pick_chain(question):
        """返回一条处理链；RunnableLambda 发现返回值是 Runnable，会用同一个输入接着调用它。"""
        if qc.parse_article(question):
            return article_chain
        return sql_chain if classify.invoke({"question": question}).route == "meta" else search_chain

    chain = RunnableLambda(pick_chain)
    for question in ["劳动法第四十四条规定了什么？", "一共有几部行政法规？", "年休假条例里，工作多久才能休带薪年假？"]:
        print(question)
        for line in chain.invoke(question):
            print(f"  {line}")
