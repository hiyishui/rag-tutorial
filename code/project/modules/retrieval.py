"""检索模块：问题 → 若干条记录（第八章第四节）。

问题里写了一部法规和条号的，直接按条号取出那几条，不算相似度（条号直达）；其余的分两步：
  取候选：BM25 和向量两路各取前 20 名，用 RRF 融合，取前 20 条；
  重排：用重排模型给这 20 条打分，取前 k 条。
问题里点了法规名、没写条号的，不按法规过滤，也在全库里找：检索文字带着出处，重排模型读得到法规名（见第八章第四节的实验）。
"""

import logging

# 屏蔽 torch 在 macOS 上一条与检索无关的警告（第四章第二节）
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

import re  # noqa: E402

from pymilvus import AnnSearchRequest, Function, FunctionType  # noqa: E402

from modules import data_preparation as dp  # noqa: E402
from modules import index_construction as ic  # noqa: E402

TOP_N = 20  # 每一路取前 20 名参与融合，也是交给重排的候选数（第四章第一、二节）
RRF = Function(name="rrf", input_field_names=[], function_type=FunctionType.RERANK, params={"reranker": "rrf", "k": 60})
RERANKER = "BAAI/bge-reranker-v2-m3"
ARTICLE = re.compile(rf"第([{dp.CN}]+|\d+)条")


def alias_table(sources):
    """问题里可能出现的法规名写法 → 简称：全称、去掉“中华人民共和国”的全称、简称。"""
    table = {}
    for source in sources:
        for item in [source] + ([source["attached"]] if source.get("attached") else []):
            for name in (item["name"], item["name"].removeprefix("中华人民共和国"), item["short"]):
                table[name] = item["short"]
    return table


ALIASES = alias_table(dp.load_sources())


def parse(question):
    """找出问题里提到的法规（简称，按出现的先后）和条号。长的写法先匹配，被占用的位置不再匹配短的写法。"""
    taken, laws = [], {}
    for alias in sorted(ALIASES, key=len, reverse=True):
        for m in re.finditer(re.escape(alias), question):
            if all(m.end() <= start or m.start() >= end for start, end in taken):
                taken.append((m.start(), m.end()))
                laws.setdefault(ALIASES[alias], m.start())
    numbers = [int(n) if n.isdigit() else dp.cn_number(n) for n in ARTICLE.findall(question)]
    return sorted(laws, key=laws.get), numbers


def ref_id(ref):
    """典型请求、评测集里引用条文的写法 → 记录的 id，如“《中华人民共和国劳动法》第四十四条” → “劳动法第四十四条”。"""
    law, label = re.match(r"《(.+)》(第.+?条)", ref).groups()
    return ALIASES[law] + label


class Retriever:
    def __init__(self, client=None):
        self.records = {r["id"]: r for r in ic.load_records()}
        self.client = client or ic.open_client()
        self.reranker = None  # 第一次重排时才加载

    def stale(self):
        """索引和 laws.jsonl 对不上的 id（用第八章第三节的指纹比对）：缺的、多的、内容变了的。空列表表示一致。"""
        indexed = ic.indexed(self.client)
        rows = {i: ic.to_row(r)["fingerprint"] for i, r in self.records.items()}
        return sorted(i for i in indexed.keys() | rows.keys() if indexed.get(i) != rows.get(i))

    def lookup(self, law, numbers):
        """条号直达：只用过滤条件取出这部法规的这几条，按条号排序。law 只会是 ALIASES 里的简称。"""
        condition = f'short == "{law}" and number in {numbers}'
        found = self.client.query(ic.COLLECTION, filter=condition, output_fields=["id", "number"])
        return [r["id"] for r in sorted(found, key=lambda r: r["number"])]

    def search(self, question, field, law=None, n=TOP_N):
        """单路检索：field 是 "dense"（向量）或 "sparse"（BM25）。返回 [(id, 分数)]。"""
        data = ic.embed([question])[0] if field == "dense" else question
        hits = self.client.search(ic.COLLECTION, data=[data], anns_field=field, limit=n,
                                  filter=f'short == "{law}"' if law else "", output_fields=["id"])[0]
        return [(h["id"], h["distance"]) for h in hits]

    def hybrid(self, question, law=None, n=TOP_N, vector=None):
        """混合检索：两路各取前 n 名，用 RRF 融合，返回前 n 条 [(id, RRF 分数)]。BM25 这一路直接传问题原文。"""
        condition = f'short == "{law}"' if law else ""
        vector = vector or ic.embed([question])[0]
        requests = [AnnSearchRequest(data=[question], anns_field="sparse", param={}, limit=n, expr=condition),
                    AnnSearchRequest(data=[vector], anns_field="dense", param={}, limit=n, expr=condition)]
        hits = self.client.hybrid_search(ic.COLLECTION, requests, ranker=RRF, limit=n, output_fields=["id"])[0]
        return [(h["id"], h["distance"]) for h in hits]

    def rerank(self, question, ids):
        """重排：把问题和每条候选的检索文字（出处 + 原文）一起交给重排模型打分，按分数从高到低返回 [(id, 分数)]。"""
        if self.reranker is None:
            from modelscope import snapshot_download
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(snapshot_download(RERANKER), max_length=512)  # 第一次运行时下载约 2.3 GB
        scores = self.reranker.predict([(question, ic.search_text(self.records[i])) for i in ids]) if ids else []
        return sorted(zip(ids, map(float, scores)), key=lambda x: -x[1])

    def retrieve(self, question, k=5):
        """检索一个问题，返回 {"route": 路线, "laws": 点名的法规, "hits": [(id, 分数)]}。条号直达的分数为 None。"""
        laws, numbers = parse(question)
        if len(laws) == 1 and numbers:  # 点了两部以上的法规时，分不清条号属于哪一部，按普通问题检索
            return {"route": "条号直达", "laws": laws, "hits": [(i, None) for i in self.lookup(laws[0], numbers)]}
        return {"route": "检索 + 重排", "laws": laws, "hits": self.rerank(question, [i for i, _ in self.hybrid(question)])[:k]}
