"""第五章第一节示例：在 LangChain 中组装生成链——检索、组织资料、提示词、模型、解析，并流式输出。

检索沿用 14_generate.py 的 Retriever（第四章的最好做法）；回答流式输出，生成完后把资料编号换成法规名和条号。
运行（在项目根目录）：uv run python code/C5/14_langchain_generation.py
"""

import os
import time
from importlib import import_module

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

gen = import_module("14_generate")

llm = ChatOpenAI(
    model=os.environ["MODEL_NAME"],
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    seed=42,
    reasoning_effort=os.getenv("REASONING_EFFORT") or None,  # 为空时不传这个参数
)
prompt = ChatPromptTemplate.from_messages([
    ("system", gen.SYSTEM),
    ("human", "<资料>\n{context}\n</资料>\n\n问题：{question}"),
])

if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    retrieved = {}  # 记下每个问题检索到的条文，生成完后用来把编号换成条文名

    def retrieve_context(question):
        docs, _ = retriever(question)
        retrieved[question] = [names[i] for i in docs]
        return gen.build_context([retriever.texts[i] for i in docs])

    chain = {"context": RunnableLambda(retrieve_context), "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

    question = "年假没休，公司要怎么补偿？"
    start, first, pieces = time.perf_counter(), None, []
    for piece in chain.stream(question):  # stream 逐段返回模型的输出
        if piece and first is None:
            first = time.perf_counter() - start
        pieces.append(piece)
    answer = "".join(pieces)
    print(f"问题：{question}\n回答：{answer}")
    print(f"（从提问到第一个字 {first:.2f} s，其中包括检索；全部完成 {time.perf_counter() - start:.2f} s）")
    print(f"给用户看的版本：{gen.render(answer, retrieved[question])}")
