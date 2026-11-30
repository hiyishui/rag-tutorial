"""第四章第四节练习 3 参考答案：支持条号范围，比如“劳动法第四十一条到第四十四条讲了什么？”。

解析出起止两个条号，用 article_no 的范围条件过滤，一次取出连续的几条。
运行（在项目根目录）：uv run python code/C4/work_12_range.py
"""

import re
from importlib import import_module

qc = import_module("12_query_construction")
NUM = r"[零一二三四五六七八九十百0-9]+"
RANGE = re.compile(rf"第(?P<start>{NUM})条?(?:到|至|～|-)第?(?P<end>{NUM})条")


def to_int(num):
    return int(num) if num.isdigit() else qc.by_article.chinese_number(num)


def parse_range(question):
    """解析条号范围，返回（法规全称或 None，起始条号，结束条号）；不是范围时返回 None。"""
    m = RANGE.search(question)
    if not m:
        return None
    return qc.find_law(question[:m.start()]), to_int(m.group("start")), to_int(m.group("end"))


def lookup_range(client, start, end, law=None):
    condition = f"article_no >= {start} and article_no <= {end}" + (f' and law == "{law}"' if law else "")
    rows = client.query(qc.COLLECTION, filter=condition, output_fields=["law", "article", "article_no"])
    return sorted(rows, key=lambda row: (row["law"], row["article_no"]))


if __name__ == "__main__":
    chunks, _, _ = qc.dist.load_corpus()
    client = qc.build(chunks)
    for question in ["劳动法第四十一条到第四十四条讲了什么？", "年休假条例第2至4条是怎么规定的？", "劳动法第四十四条规定了什么？"]:
        parsed = parse_range(question)
        if parsed is None:
            print(f"{question} → 不是条号范围，按单条处理：{qc.parse_article(question)[:2]}")
            continue
        law, start, end = parsed
        rows = lookup_range(client, start, end, law)
        print(f"{question} → {law}，第 {start} 到 {end} 条，查到 {len(rows)} 条：{'、'.join(row['article'] for row in rows)}")
