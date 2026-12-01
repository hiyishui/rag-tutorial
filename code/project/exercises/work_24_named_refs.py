"""第八章第五节练习 1 参考答案：核对回答正文里直接写出的条号。

check() 只核对 [1]、[2] 这样的资料编号。模型还常在正文里直接写“根据《中华人民共和国劳动合同法》第四十七条”，
这些条号不经过编号，check() 核对不到。这里用第四节练习 3 认引用的正则，把回答正文里写出的条号找出来，分三类：
  在资料里：就是资料中的某一条；
  资料里提到过：不在资料里，但资料的条文或第一行提到了它，模型只看到条号、看不到内容；
  资料里没有：资料完全没提到，只可能来自模型自己的知识。
对 24_answers.py 里调用模型的 17 个问题各生成一遍回答。要先运行过 main.py build-index；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_24_named_refs.py
"""

import json
import re
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]  # 让脚本能导入 code/project/ 下的模块和实验脚本
import config  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402

import work_23_expand_refs as refs  # noqa: E402

answers = import_module("24_answers")  # 文件名以数字开头，用 import_module 复用它的问题


def mentions(text, short=None):
    """文字里写出的条号 → 记录 id，按出现的先后；“本法第X条”算作 short 这部法规的。语料里没有的条号也保留。"""
    ids = []
    for m in refs.REFERENCE.finditer(text):
        name = m.group(1) or m.group(2)
        law = rt.ALIASES[name] if name else short
        ids += [f"{law}第{n}条" for n in re.findall(rf"第([{refs.CN}]+)条", m.group(3))]
    return list(dict.fromkeys(ids))


def classify(answer, used, records):
    """回答正文里写出的每个条号 → 类别。"""
    ids = {r["id"] for r in used}
    seen = {i for r in used for i in mentions(r["text"], r["short"]) + mentions(gen.header(r), r["short"])}
    return {i: "在资料里" if i in ids else "资料里提到过" if i in seen
            else "资料里没有" + ("" if i in records else "，语料里也没有这一条") for i in mentions(answer)}


if __name__ == "__main__":
    retriever = rt.Retriever()
    questions = [x["question"] for x in json.loads(config.TYPICAL.read_text(encoding="utf-8"))]
    questions += [q for items in answers.GROUPS.values() for q, _, _ in items]
    counts = {}
    for question in questions:
        context, used = gen.build_context([retriever.records[i] for i, _ in retriever.retrieve(question)["hits"]])
        found = classify(gen.generate(question, context)[0], used, retriever.records)
        for kind in found.values():
            counts[kind] = counts.get(kind, 0) + 1
        if found:
            print(f"【{question}】\n  " + "；".join(f"{i}（{kind}）" for i, kind in found.items()))
    print(f"\n{len(questions)} 个回答，正文里写出条号 {sum(counts.values())} 处：" + "，".join(f"{k} {v} 处" for k, v in counts.items()))
