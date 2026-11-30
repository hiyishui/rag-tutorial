"""第二章第二节练习 3 参考答案：把第一节加载的延迟退休决定（DOCX）正文切成块。

《决定》正文按“一、二、……”分项，后面附了一部《办法》，《办法》按条编号；附件目录不要。
运行（在项目根目录）：uv run python code/C2/work_05_split_decision.py
"""

import re
from importlib import import_module

from langchain_core.documents import Document

by_article = import_module("05_split_by_article")
loaders = import_module("04_loaders")
ITEM = re.compile(r"^[一二三四五六七八九十]+、")
ANNEX_TITLE = re.compile(r"^国务院关于.+的办法$")  # 《决定》批准的《办法》，正文里单独占一行


def split_decision(doc):
    """“一、”式的项和“第X条”各成一块；遇到《办法》的标题就换 title；标题下、第一项（条）前的说明记为“序言”。"""
    chunks, title = [], doc.metadata["title"]
    for line in doc.page_content.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("附件"):  # 附件目录：对照表已经由第一节作为表格记录单独加载
            break
        if ANNEX_TITLE.match(line):
            title = line
            continue
        if m := by_article.ARTICLE.match(line):
            unit = m.group(1)
        elif m := ITEM.match(line):
            unit = m.group()
        elif chunks and chunks[-1].metadata["title"] == title:
            chunks[-1].page_content += "\n" + line  # 同一项（条）的后续段落
            continue
        else:
            unit = "序言"
        chunks.append(Document(page_content=line, metadata={**doc.metadata, "title": title, "article": unit}))
    return chunks


if __name__ == "__main__":
    doc = next(loaders.DocxLawLoader().lazy_load())  # 第一个 Document 是《决定》的正文
    lines = [line for line in doc.page_content.splitlines() if line.strip()]

    print("== 1. 直接用 split_law ==")
    plain = by_article.split_law(doc)
    first = next(i for i, line in enumerate(lines) if by_article.ARTICLE.match(line))
    print(f"{len(plain)} 块，条号连续：{'是' if by_article.numbers_ok(plain) else '否'}；"
          f"title 全是：{ {c.metadata['title'] for c in plain} }")
    print(f"第一条之前的 {first} 段没有进入任何一块，例如：{lines[1][:20]}…")

    print("\n== 2. 用 split_decision ==")
    chunks = split_decision(doc)
    for chunk in chunks:
        print(f"《{chunk.metadata['title'][:10]}…》{chunk.metadata['article']}：{chunk.page_content[:18]}…".replace("\n", "⏎"))

    print("\n== 3. 核对：每部分的编号都从一开始连续 ==")
    for title in dict.fromkeys(c.metadata["title"] for c in chunks):
        units = [c.metadata["article"] for c in chunks if c.metadata["title"] == title and c.metadata["article"] != "序言"]
        numbers = [by_article.chinese_number(u.strip("第条、")) for u in units]
        ok = numbers == list(range(1, len(numbers) + 1))
        print(f"《{title[:10]}…》：{units[0]}到{units[-1]}共 {len(units)} 个，编号连续：{'是' if ok else '否'}")
