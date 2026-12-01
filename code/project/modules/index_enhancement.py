"""索引增强：给检索文字补上下文，以及父子块（第九章第二节）。

上下文增强，在第八章第三节的“出处 + 原文”之外再试一种：
  模型写的说明：让模型读整部法规，为每条写一两句说明，放在出处和原文之间（Anthropic 的“上下文检索”）。
父子块，两种用法：
  子块检索：每一款、每一项单独建索引，检索到子块，返回它所在的条，再用整条重排；
  父块生成：检索照旧，交给模型时把每条换成它所在的章，资料给得更完整。
"""

import json
import re
import time

from pymilvus import MilvusClient

import config
from modules import evaluation as ev
from modules import index_construction as ic

CONTEXT_PROMPT = ("<文档>\n{document}\n</文档>\n\n下面是这部法规里的一条：\n<条文>\n{article}\n</条文>\n\n"
                  "请用一两句话交代这一条在整部法规中的位置和作用，帮助检索时找到它：它规定的是什么事、适用于什么情形；"
                  "条文里引用了本法其他条文的，写明被引用的条文讲的是什么。只根据文档写，不要编造。只输出这一两句话。")
CONTEXT_CTX = 16384  # 最长的《劳动合同法》约 7000 个 token，整部放进提示词，默认的 4096 装不下
ITEM = re.compile(r"^（[一二三四五六七八九十]+）")  # 项以“（一）”开头
PARENT_MAX = 4000  # 不分章的法规，这么多字以内的整部作父块；和最大的一章（约 4000 字）差不多
NEIGHBORS = 2  # 更长的不分章法规，父块取前后各 2 条


def by_law(records):
    """{法规简称: 按原文顺序排列的记录}。"""
    laws = {}
    for r in records:
        laws.setdefault(r["short"], []).append(r)
    return laws


def law_document(records):
    """一部法规的全文：法规名、章节标题和各条原文，按原文顺序。"""
    lines, chapter, section = [f"《{records[0]['law']}》"], None, None
    for r in records:
        if r["chapter"] and r["chapter"] != chapter:
            lines.append(r["chapter"])
        if r["section"] and r["section"] != section:
            lines.append(r["section"])
        chapter, section = r["chapter"], r["section"]
        lines.append(r["text"])
    return "\n".join(lines)


def load_contexts(path=config.CONTEXTS):
    """{id: 模型写的说明}；文件不存在时为空。"""
    if not path.exists():
        return {}
    return {row["id"]: row["context"] for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def write_contexts(records, path=config.CONTEXTS):
    """为每条生成说明，一条写一行。已经写过的跳过，中断以后再运行，从断开的地方接着写。
    同一部法规的条文连着生成：提示词开头的全文相同，Ollama 能复用上一次算好的这部分，每条只要两三秒。"""
    done = load_contexts(path)
    with path.open("a", encoding="utf-8") as f:
        for law in by_law(records).values():
            document = law_document(law)
            for r in law:
                if r["id"] in done:
                    continue
                start = time.perf_counter()
                prompt = CONTEXT_PROMPT.format(document=document, article=r["text"])
                answer = ev.ollama_chat([{"role": "user", "content": prompt}], num_ctx=CONTEXT_CTX, num_predict=200)
                done[r["id"]] = answer["message"]["content"].strip()
                f.write(json.dumps({"id": r["id"], "context": done[r["id"]], "seconds": round(time.perf_counter() - start, 1)},
                                   ensure_ascii=False) + "\n")
                f.flush()
    return done


def context_text(record, contexts):
    """出处、模型写的说明、原文，各占一行。"""
    lines = ic.search_text(record).split("\n", 1)
    return f"{lines[0]}\n{contexts[record['id']]}\n{lines[1]}"


def children(record):
    """把一条拆成子块，返回 [(子块 id, 检索文字)]。每一款、每一项一个子块（条文里一款或一项占一行，第八章第二节）；
    项单独看不出在说什么，前面接上它所属的那一款，比如“有下列情形之一的，用人单位应当向劳动者支付经济补偿：”。
    检索文字的第一行同样是出处。"""
    where = ic.search_text(record).split("\n", 1)[0]
    parts, lead = [], ""
    for line in filter(None, (x.strip() for x in record["text"].split("\n"))):
        if ITEM.match(line) and lead:
            parts.append(f"{lead}\n{line}")
        else:
            lead = line
            parts.append(line)
    return [(f"{record['id']}#{n}", f"{where}\n{text}") for n, text in enumerate(parts, 1)]


def parent_ids(record, laws):
    """父块：分章的法规取所在的章；不分章的，PARENT_MAX 字以内取整部，更长的取前后各 NEIGHBORS 条。返回记录 id，按原文顺序。"""
    law = laws[record["short"]]
    if record["chapter"]:
        return [r["id"] for r in law if r["chapter"] == record["chapter"]]
    if sum(len(r["text"]) for r in law) <= PARENT_MAX:
        return [r["id"] for r in law]
    n = next(i for i, r in enumerate(law) if r["id"] == record["id"])
    return [r["id"] for r in law[max(0, n - NEIGHBORS):n + NEIGHBORS + 1]]


def build_index(path, rows):
    """在 path 另建一个索引，结构同第八章第三节：rows 是 [(id, 检索文字, 对应的记录)]。返回打开的 client。
    只用于实验对比，不影响主索引 data/project/laws.db。"""
    client = MilvusClient(str(path))
    if client.has_collection(ic.COLLECTION):
        client.drop_collection(ic.COLLECTION)
    ic.create_collection(client)
    data = [{**ic.to_row(record), "id": i, "search_text": text} for i, text, record in rows]
    for row, vector in zip(data, ic.embed([row["search_text"] for row in data])):
        row["dense"] = vector
    client.insert(ic.COLLECTION, data)
    client.load_collection(ic.COLLECTION)
    return client
