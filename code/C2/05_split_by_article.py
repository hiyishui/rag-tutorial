"""第二章第二节示例：按文档结构切分——法规按“条”切，所属章节和条号记进元数据。

输入有两类：第一章的三份法规（纯文本），以及第一节 04_loaders.py 加载的网页版、OCR 版《超龄规定》。
运行（在项目根目录）：uv run python code/C2/05_split_by_article.py
"""

import re
import statistics
from importlib import import_module

from langchain_core.documents import Document

why = import_module("05_why_chunk")
# 条号后面一般有空格：网页版是全角空格，OCR 版是普通空格，OCR 偶尔还会把空格丢掉，所以空格可有可无
ARTICLE = re.compile(r"^(第([一二三四五六七八九十百零]+)条)[\u3000 ]?")
HEADING = re.compile(r"^第[一二三四五六七八九十百零]+([编章节])[\u3000 ]")
DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def load_c1_law(name):
    """第一章的法规文件：第 1 行是法规名，第 2 行是题注，第 3 行起是正文。"""
    lines = why.read_law(name).splitlines()
    metadata = {"title": lines[0].strip("《》"), "source": f"data/C1/{name}"}
    return Document(page_content="\n".join(lines[2:]), metadata=metadata)


def split_law(doc):
    """遇到编、章、节标题只记下来；遇到条号开始新的一块；其余的行（款、项）接在当前这一块后面。"""
    chunks, headings = [], {}
    for line in doc.page_content.splitlines():
        line = line.strip()
        if not line:
            continue
        if m := HEADING.match(line):
            level = "编章节".index(m.group(1))
            headings = {k: v for k, v in headings.items() if k < level}  # 新的一章开始时，清掉上一章的节
            headings[level] = re.sub(r"[\u3000 ]+", " ", line)  # 统一成一个普通空格
        elif m := ARTICLE.match(line):
            path = " / ".join(headings[k] for k in sorted(headings))
            metadata = {**doc.metadata, "chapter": path or None, "article": m.group(1)}
            chunks.append(Document(page_content=line, metadata=metadata))
        elif chunks:
            chunks[-1].page_content += "\n" + line
    return chunks


def chinese_number(text):
    """把中文数字转成整数，够条号用（一到九百九十九）。

    遇到数字先记下；遇到“十”“百”就乘上去累加。例如“一百零七”：一 → 百（累加 100）→ 零 → 七，结果 100 + 7 = 107。
    """
    total, digit = 0, 0
    for ch in text:
        if ch in DIGITS:
            digit = DIGITS[ch]
        else:  # “十”或“百”：前面没有数字时按 1 算，如“十一”
            total += (digit or 1) * (10 if ch == "十" else 100)
            digit = 0
    return total + digit


def numbers_ok(chunks):
    """核对：条号应该从第一条开始逐条加一，没有跳号、重号。"""
    numbers = [chinese_number(c.metadata["article"][1:-1]) for c in chunks]
    return numbers == list(range(1, len(numbers) + 1))


def squash(text):
    return re.sub(r"\s+", "", text)


if __name__ == "__main__":
    print("== 1. 第一章的三份法规 ==")
    all_chunks = []
    for name in why.LAWS:
        chunks = split_law(load_c1_law(name))
        all_chunks += chunks
        lengths = [len(c.page_content) for c in chunks]
        chapters = len({c.metadata["chapter"] for c in chunks if c.metadata["chapter"]})
        print(f"{chunks[0].metadata['title']}：{len(chunks)} 块，{f'分 {chapters} 章' if chapters else '不分章'}；每块 {min(lengths)}–{max(lengths)} 字，"
              f"中位数 {statistics.median(lengths)} 字；条号连续：{'是' if numbers_ok(chunks) else '否'}")
    example = next(c for c in all_chunks if c.metadata["article"] == "第四十四条")
    print(f"示例 metadata：{example.metadata}")
    print(f"示例 page_content：{example.page_content[:40]}…".replace("\n", "⏎"))

    print("\n== 2. 最短的块：离开元数据就看不懂 ==")
    for chunk in sorted(all_chunks, key=lambda c: len(c.page_content))[:3]:
        print(f"{len(chunk.page_content):3d} 字  {chunk.page_content}    ← 出自《{chunk.metadata['title']}》")

    print("\n== 3. 第一节的网页版与 OCR 版：条号后的空格不同，切分结果是否一致 ==")
    loaders = import_module("04_loaders")
    html_doc, ocr_doc = next(loaders.GovHtmlLoader().lazy_load()), next(loaders.OcrPdfLoader().lazy_load())
    no_space = [line[:10] for line in ocr_doc.page_content.splitlines() if re.match(r"^第[一二三四五六七八九十百零]+条[^\u3000 ]", line)]
    strict = sum(bool(re.match(r"^第[一二三四五六七八九十百零]+条[\u3000 ]", line)) for line in ocr_doc.page_content.splitlines())
    print(f"OCR 版里条号后面没有空格的行：{no_space}；如果要求条号后必须有空格，只能认出 {strict} 条")
    html_chunks, ocr_chunks = split_law(html_doc), split_law(ocr_doc)
    same_numbers = [c.metadata["article"] for c in html_chunks] == [c.metadata["article"] for c in ocr_chunks]
    differ = [h.metadata["article"] for h, o in zip(html_chunks, ocr_chunks) if squash(h.page_content) != squash(o.page_content)]
    print(f"网页版 {len(html_chunks)} 块，OCR 版 {len(ocr_chunks)} 块；条号都连续：{'是' if numbers_ok(html_chunks) and numbers_ok(ocr_chunks) else '否'}；"
          f"条号一一对应：{'是' if same_numbers else '否'}；"
          f"去掉空白后正文不同的条：{differ}")
    print(f"OCR 版第一块的 metadata：{ocr_chunks[0].metadata}")
