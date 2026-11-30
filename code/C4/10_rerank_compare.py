"""第四章第二节示例：在 24 个问题上比较三种排序——只用混合检索、交叉编码器重排、大模型逐条打分重排。

大模型重排要调用生成模型 480 次（24 题 × 20 条候选），全程约 3 分钟。
运行（在项目根目录）：uv run python code/C4/10_rerank_compare.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py

import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from importlib import import_module  # noqa: E402

from openai import OpenAI  # noqa: E402

cross = import_module("10_cross_encoder")
fusion, lexical, dist = cross.fusion, cross.lexical, cross.dist
llm = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])  # .env 在导入时已读取
MODEL = os.environ["MODEL_NAME"]
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}
PROMPT = ("判断下面这条法条能否回答用户的问题。只输出一个数字：2 表示能直接回答，1 表示相关但不能直接回答，0 表示无关。\n\n"
          "问题：{question}\n\n法条：《{law}》{text}")


def llm_score(question, chunk):
    """让生成模型给一条候选打 0、1、2 分；回答里找不到这三个数字时记 0 分。"""
    prompt = PROMPT.format(question=question, law=chunk.metadata["title"], text=chunk.page_content)
    resp = llm.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                       temperature=0, seed=42, max_tokens=5, **EXTRA)
    found = re.search(r"[012]", resp.choices[0].message.content or "")
    return int(found.group()) if found else 0


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    texts = [c.page_content for c in chunks]
    bm25, dense = lexical.BM25(texts), dist.similarity_matrix(questions, chunks)
    ranks, seconds = defaultdict(list), defaultdict(float)
    reranker.predict([("预热", "预热")])  # 两种方法都先预热一次（加载模型、编译计算图），第一次的额外耗时不计入
    llm_score("预热", chunks[0])

    print("== 1. 正确条文排第几（重排只在混合检索的前 20 条里排）==")
    print("题号  向量  混合  交叉编码器  大模型  问题")
    for q, (question, g) in enumerate(zip(questions, golds)):
        cand = cross.candidates(bm25, dense[q], question)
        start = time.perf_counter()
        order, _ = cross.rerank(reranker, question, [texts[i] for i in cand])
        seconds["交叉编码器"] += time.perf_counter() - start
        start = time.perf_counter()
        scores = [llm_score(question, chunks[i]) for i in cand]
        seconds["大模型"] += time.perf_counter() - start
        llm_order = sorted(range(len(cand)), key=lambda j: (-scores[j], j))  # 同分时保持混合检索的先后顺序
        row = {"向量": fusion.rank_in(fusion.top(dense[q], len(chunks)), g), "混合": fusion.rank_in(cand, g),
               "交叉编码器": fusion.rank_in([cand[j] for j in order], g),
               "大模型": fusion.rank_in([cand[j] for j in llm_order], g)}
        for name, r in row.items():
            ranks[name].append(r)
        print(f"{q + 1:>3}{row['向量']:>6}{row['混合']:>6}{row['交叉编码器']:>10}{row['大模型']:>8}  {question[:24]}")

    print("\n== 2. 汇总：第 1 名命中数 / 前 3 名命中数 / MRR ==")
    print("方法            口语 16 题      原文措辞或条号 8 题      全部 24 题")
    for name, r in ranks.items():
        print(f"{name:<8}{fusion.summary(r[:16]):>18}{fusion.summary(r[16:]):>22}{fusion.summary(r):>20}")

    print("\n== 3. 重排平均每题用时（20 条候选）==")
    for name, total in seconds.items():
        print(f"{name}：{total / len(questions):.2f} s")
