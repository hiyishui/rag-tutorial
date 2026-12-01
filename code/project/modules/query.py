"""查询理解：检索之前先把问题变一变（第九章第一节）。

四种做法：
  对照表（glossary）：查 data/project/glossary.json，在问题后面补上口语说法对应的法律用语，原话一字不改；检索和重排都用补过的问题；
  改写（rewrite）：原问题和模型改写后的问题各取 20 条候选，用 RRF 合并成 20 条，再用原问题重排；
  HyDE（hyde）：模型写的假想条文和原问题的向量取平均，用于向量这一路；BM25 一路和重排都用原问题；
  分解（decompose）：模型拆出的每个小问题各自检索、重排，再轮流各取一条；没拆开的照常检索。
后三种的提示词沿用第四章第三节，都留着原问题这一路，变换错了还有退路。
问题里有条号的不变换，照常走第八章第四节的路线（第四章第三节：有条号的问题最容易被改坏）。
"""

import json
import time

import numpy as np

import config
from modules import index_construction as ic
from modules import llm
from modules import retrieval as rt

REWRITE = ("你是法律检索助手。法律条文使用规范的法律用语，用户提问常用日常口语。"
           "请把用户的问题改写成一句适合检索劳动法律法规条文的查询：把口语换成法律条文中常用的说法。"
           "不要回答问题，不要添加问题里没有的法规名称、条号或数字。只输出改写后的查询。\n\n问题：{question}")
HYDE = ("请写一段能回答下面问题的中国劳动法律法规条文。模仿法条的用语和格式，写一到三句话，"
        "不要写条号和法规名称，不要解释。\n\n问题：{question}")
DECOMPOSE = ("下面的问题可能包含几个需要分别查找法律依据的小问题。请把它拆成几个独立的检索查询，每行一个，"
             "每个查询都要能单独看懂；如果只有一个问题，就原样输出一行。不要回答问题，不要编号，不要输出其他内容。\n\n问题：{question}")
PROMPTS = {"rewrite": REWRITE, "hyde": HYDE, "decompose": DECOMPOSE}
ROUTES = {"rewrite": "改写 + 重排", "hyde": "HyDE + 重排", "decompose": "分解 + 重排"}


def load_glossary(path=config.GLOSSARY):
    """对照表：{法律用语: [口语说法, ...]}。"""
    return json.loads(path.read_text(encoding="utf-8"))


def check_glossary(glossary, records):
    """检查对照表，返回发现的问题（空列表表示通过）：每个法律用语都要在条文里原样出现过，否则补上它也匹配不到什么。"""
    text = "".join(r["text"] for r in records.values())
    return [f"条文里没有“{legal}”" for legal in glossary if legal not in text]


def expand(question, glossary):
    """在问题后面补上口语说法对应的法律用语，原话一字不改；问题里已经有的法律用语不再补。没有可补的，原样返回。"""
    terms = [legal for legal, spoken in glossary.items() if legal not in question and any(s in question for s in spoken)]
    return f"{question}（{'、'.join(terms)}）" if terms else question


def fuse(*orders, n=rt.TOP_N, k=60):
    """RRF 合并几份排序：在一份排序里排第 r 名，得 1/(k + r) 分，各份相加；k 取 60，同第四章第一节。返回前 n 个 id。"""
    scores = {}
    for order in orders:
        for r, i in enumerate(order, 1):
            scores[i] = scores.get(i, 0) + 1 / (k + r)
    return sorted(scores, key=lambda i: -scores[i])[:n]


def mean_vector(*texts):
    """几段文字的向量各自归一化后取平均。HyDE 用它让假想条文和原问题各占一半（第四章第三节）。"""
    vectors = np.array(ic.embed(list(texts)))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).mean(axis=0).tolist()


def take_turns(lists):
    """几份排好的 [(id, 分数)] 轮流各取一个，去掉重复：先取各份的第 1 名，再取各份的第 2 名……直到都取完。"""
    merged = {}
    for rank in range(max(map(len, lists))):
        for hits in lists:
            if rank < len(hits) and hits[rank][0] not in merged:
                merged[hits[rank][0]] = hits[rank]
    return list(merged.values())


class QueryRetriever:
    """在检索器外面包一层，检索之前先变换问题。retrieve 的参数和返回值同 Retriever.retrieve，
    可以直接交给评估（evaluation.answer_item）和多轮对话（Conversation）使用。"""

    def __init__(self, base, mode, transforms=None):
        self.base, self.mode, self.records = base, mode, base.records
        self.transforms = {} if transforms is None else transforms  # 问题 → 变换结果和用时；实验把它存进缓存
        self.glossary = load_glossary() if mode == "glossary" else None

    def __getattr__(self, name):
        return getattr(self.base, name)  # hybrid、rerank、lookup 等照用原来的检索器

    def transform(self, question):
        """调用模型变换问题；同一个问题只调用一次。max_tokens 防止模型陷入重复、停不下来（第八章第六节）。"""
        if question not in self.transforms:
            start = time.perf_counter()
            text = llm.chat([{"role": "user", "content": PROMPTS[self.mode].format(question=question)}],
                            max_tokens=300).strip()
            self.transforms[question] = {"text": text, "seconds": time.perf_counter() - start}
        return self.transforms[question]["text"]

    def candidates(self, question):
        """取 20 条候选。改写：原问题和改写后的问题各取 20 条，合并；HyDE：向量一路用平均后的向量，BM25 一路用原问题。"""
        if self.mode == "rewrite":
            return fuse(*([i for i, _ in self.base.hybrid(q)] for q in (question, self.transform(question))))
        return [i for i, _ in self.base.hybrid(question, vector=mean_vector(self.transform(question), question))]

    def retrieve(self, question, k=5):
        laws, numbers = rt.parse(question)
        if self.mode == "none" or numbers:
            return self.base.retrieve(question, k)
        if self.mode == "glossary":
            expanded = expand(question, self.glossary)
            return self.base.retrieve(expanded, k) | {"query": expanded}
        if self.mode == "decompose":
            parts = [p.strip() for p in self.transform(question).splitlines() if p.strip()]
            if len(parts) < 2:
                return self.base.retrieve(question, k)
            hits = take_turns([self.base.rerank(p, [i for i, _ in self.base.hybrid(p)]) for p in parts])
        else:
            hits = self.base.rerank(question, self.candidates(question))
        return {"route": ROUTES[self.mode], "laws": laws, "hits": hits[:k] if k else hits}
