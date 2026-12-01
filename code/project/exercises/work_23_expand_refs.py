"""第八章第四节练习 3 参考答案：顺着引用，把被引用的条文也取出来。

检索结果的前 5 条里，条文写着“本法第三十九条”“《中华人民共和国劳动法》第四十四条”“劳动合同法第四十七条”这样的引用，
就把被引用的条接在后面。看 5 个典型请求的 12 条依据能多找到几条，又多带进来多少条。
只认语料里有的法规；“依照国家有关规定”这种不写条号的引用认不出来。要先运行过 main.py build-index。
运行（在 code/project/ 目录下）：uv run python exercises/work_23_expand_refs.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import retrieval as rt  # noqa: E402

CN = rt.dp.CN
ARTICLES = rf"((?:第[{CN}]+条(?:第[{CN}]+款)?(?:第[{CN}]+项)?[、和或及至]?)+)"  # 一串条号：第三十九条和第四十条第一项、
NAMES = "|".join(re.escape(a) for a in sorted(rt.ALIASES, key=len, reverse=True))
REFERENCE = re.compile(rf"(?:《({NAMES})》|({NAMES})|本(?:法|条例|规定|办法|解释)){ARTICLES}")


def references(record, records):
    """这一条引用的、语料里存在的其他记录，按出现的先后。"""
    ids = []
    for m in REFERENCE.finditer(record["text"]):
        short = rt.ALIASES[m.group(1) or m.group(2)] if (m.group(1) or m.group(2)) else record["short"]
        ids += [f"{short}第{n}条" for n in re.findall(rf"第([{CN}]+)条", m.group(3))]
    return [i for i in dict.fromkeys(ids) if i in records and i != record["id"]]


if __name__ == "__main__":
    retriever = rt.Retriever()
    requests = json.loads(config.TYPICAL.read_text(encoding="utf-8"))
    before = after = extra = 0
    for x in requests:
        gold = [rt.ref_id(ref) for ref in x["basis"]]
        hits = [i for i, _ in retriever.retrieve(x["question"])["hits"]]
        added = []
        for i in hits:
            added += [j for j in references(retriever.records[i], retriever.records) if j not in hits + added]
        before += sum(g in hits for g in gold)
        after += sum(g in hits + added for g in gold)
        extra += len(added)
        print(f"请求 {x['id']}：补上 {len(added)} 条" + (f"：{'、'.join(added)}" if added else "")
              + "".join(f"\n  ← 依据 {g}" for g in gold if g in added))
    total = sum(len(x["basis"]) for x in requests)
    print(f"\n{total} 条依据：只看检索结果 {before}/{total}，补上引用后 {after}/{total}；"
          f"平均每个请求多带进来 {extra / len(requests):.1f} 条")
