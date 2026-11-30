"""第四章第三节示例：查询改写与扩展——检索之前，先让大模型把问题变一变。

本文件定义三种变换（改写、多查询、HyDE）的提示词和检索用的辅助函数，供本节其他脚本复用。
直接运行时，先看第 6 题的口语和法条用语差在哪里，再看三种变换分别把它变成了什么。
运行（在项目根目录）：uv run python code/C4/11_query_transform.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py

import os  # noqa: E402
from collections import defaultdict  # noqa: E402
from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
from openai import OpenAI  # noqa: E402

cross = import_module("10_cross_encoder")
fusion, lexical, dist = cross.fusion, cross.lexical, cross.dist
basics = dist.basics
llm = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])  # .env 在导入时已读取
MODEL = os.environ["MODEL_NAME"]
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}

REWRITE = ("你是法律检索助手。法律条文使用规范的法律用语，用户提问常用日常口语。"
           "请把用户的问题改写成一句适合检索劳动法律法规条文的查询：把口语换成法律条文中常用的说法。"
           "不要回答问题，不要添加问题里没有的法规名称、条号或数字。只输出改写后的查询。\n\n问题：{question}")
MULTI_QUERY = ("你是法律检索助手。请为下面的问题写出 3 个不同的检索查询，用于在劳动法律法规条文中查找依据："
               "从不同角度、用法律条文中常用的说法表达同一个问题。不要回答问题，不要添加问题里没有的法规名称、条号或数字。"
               "每行一个查询，不要编号，不要输出其他内容。\n\n问题：{question}")
HYDE = ("请写一段能回答下面问题的中国劳动法律法规条文。模仿法条的用语和格式，写一到三句话，"
        "不要写条号和法规名称，不要解释。\n\n问题：{question}")


def chat(prompt):
    """调用生成模型，返回去掉首尾空白的回答。"""
    resp = llm.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                       temperature=0, seed=42, max_tokens=300, **EXTRA)
    return resp.choices[0].message.content.strip()


def lines(text):
    """多行输出拆成列表，去掉空行。"""
    return [line.strip() for line in text.splitlines() if line.strip()]


def rewrite(question):
    return chat(REWRITE.format(question=question))


def multi_query(question):
    return lines(chat(MULTI_QUERY.format(question=question)))


def hyde(question):
    return chat(HYDE.format(question=question))


def weighted_rrf(ranked_lists, weights):
    """带权重的 RRF：第 i 路里排第 r 名的文档得 weights[i] / (60 + r) 分。权重全为 1 时就是上一节的 RRF。"""
    fused = defaultdict(float)
    for ranked, w in zip(ranked_lists, weights):
        for r, doc in enumerate(ranked, start=1):
            fused[doc] += w / (fusion.RRF_K + r)
    return sorted(fused, key=fused.get, reverse=True)


class Searcher:
    """提前算好全部条文的向量、建好 BM25 索引；之后每次检索只需要算查询的向量。"""

    def __init__(self, chunks):
        self.texts = [c.page_content for c in chunks]
        self.vectors = basics.normalize(basics.embed(self.texts))
        self.bm25 = lexical.BM25(self.texts)

    def dense(self, *texts):
        """查询和每条条文的余弦相似度。传入几段文字时（HyDE 用），先把它们的向量取平均。"""
        v = basics.normalize(basics.embed(list(texts))).mean(axis=0)
        return self.vectors @ (v / np.linalg.norm(v))

    def hybrid(self, query, dense=None):
        """上一节的混合检索：BM25 和向量两路各取前 20 名，RRF 融合后取前 20 条。dense 可以换成别的向量分数。"""
        dense = self.dense(query) if dense is None else dense
        return fusion.rrf([fusion.top(self.bm25.scores(query)), fusion.top(dense)])[0][:fusion.TOP_N]


if __name__ == "__main__":
    reranker = cross.load_reranker()
    chunks, items, gold = dist.load_corpus()
    searcher = Searcher(chunks)
    question, g = items[5]["question"], gold[5]  # 第 6 题
    legal = "法定休假日安排劳动者工作的，工资报酬是多少？"  # 手写的法条用语说法，作为对照

    print("== 1. 口语和法条用语差在哪里：第 6 题 ==")
    print(f"问题：{question}")
    print(f"正确条文：《劳动法》第四十四条 {searcher.texts[g].splitlines()[3]}")
    words = list(dict.fromkeys(lexical.tokenize(question)))
    print(f"问题切出的词：{' '.join(words)}")
    print(f"其中出现在第四十四条里的：{' '.join(w for w in words if w in searcher.bm25.docs[g])}")
    for label, query in [("原问题", question), ("换成法条用语（手写）", legal)]:
        dense = searcher.dense(query)
        score = reranker.predict([(query, searcher.texts[g])])[0]
        print(f"{label}：{query}")
        print(f"  正确条文排第几：向量检索第 {fusion.rank_in(fusion.top(dense, len(chunks)), g)} 名，"
              f"混合检索第 {fusion.rank_in(searcher.hybrid(query, dense), g)} 名；重排模型给它打 {score:.3f} 分")

    print("\n== 2. 让大模型来变：三种变换的输出（第 6 题）==")
    for name, transform in [("改写", rewrite), ("多查询", multi_query), ("HyDE", hyde)]:
        out = transform(question)
        print(f"【{name}】")
        for line in out if isinstance(out, list) else [out]:
            print(f"  {line}")
