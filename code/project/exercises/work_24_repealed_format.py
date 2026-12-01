"""第八章第五节练习 3 参考答案：已废止的款，怎样交给模型？

劳动争议解释（一）第三十二条的第一款已经废止，第二款仍然有效。比较资料里的三种写法：
  A 现在的写法：废止的款前面标“（已废止）”，第一行写明哪一款何时废止；
  B 逐款标注：每款前写出款号，废止的款注明“已废止，不能作为依据”；
  C 删掉原文：废止的款只留一句“第一款已废止，原文略”。
只改这一条的写法，其余资料和提示词不变，用两种问法各问一遍。要先运行过 main.py build-index；约半分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_24_repealed_format.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402

CN = "一二三四五六七八九十"
QUESTIONS = ["退休返聘人员和单位发生争议，法院按劳务关系处理吗？", "我已经领退休金了，又去新单位上班，算劳动关系还是劳务关系？"]


def by_paragraph(record):
    """B：每款前写出款号，废止的款注明不能作为依据。"""
    number, _, body = record["text"].partition("　")
    gone = {x["paragraph"] for x in record["repealed"]}
    lines = [f"第{CN[i - 1]}款{'（已废止，不能作为依据）' if i in gone else ''}：{p.removeprefix('（已废止）')}"
             for i, p in enumerate(body.split("\n"), 1)]
    return {**record, "text": number + "\n" + "\n".join(lines)}


def drop_text(record):
    """C：废止的款只留一句说明。"""
    number, _, body = record["text"].partition("　")
    lines = [f"（第{CN[i - 1]}款已废止，原文略）" if p.startswith("（已废止）") else p for i, p in enumerate(body.split("\n"), 1)]
    return {**record, "text": number + "　" + "\n".join(lines)}


if __name__ == "__main__":
    retriever = rt.Retriever()
    for question in QUESTIONS:
        hits = [retriever.records[i] for i, _ in retriever.retrieve(question)["hits"]]
        print(f"== {question} ==\n资料：" + "；".join(r["id"] for r in hits))
        for name, rewrite in [("A 现在的写法", None), ("B 逐款标注", by_paragraph), ("C 删掉原文", drop_text)]:
            records = [rewrite(r) if rewrite and r.get("repealed") else r for r in hits]
            if rewrite:
                print(f"-- {name}，这一条写成：\n" + next(r["text"] for r in records if r.get("repealed")))
            context, used = gen.build_context(records)
            print(f"-- {name}，回答：\n{gen.render(gen.generate(question, context)[0], used)}\n")
