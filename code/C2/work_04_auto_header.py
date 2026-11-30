"""第二章第一节练习 3 参考答案：不写死页眉页脚的位置，按“跨页重复”自动识别。

规则：在页面最上或最下 15% 的区域内，并且文字在至少两页出现过、或者是页码样式（只有数字和横线）的文本框，
视为页眉页脚。删掉它们之后，关掉 04_pdf_layout.py 里写死的阈值，再和 HTML 版对比。
运行（在项目根目录）：uv run python code/C2/work_04_auto_header.py
"""

import re
from collections import defaultdict
from importlib import import_module

pdf_demo = import_module("04_parse_pdf")
layout_demo = import_module("04_pdf_layout")
html_demo = import_module("04_parse_html")

EDGE = 0.15
PAGE_NUMBER = re.compile(r"^[-—–\s]*\d{1,4}[-—–\s]*$")


def find_furniture(pages):
    """返回 {(页号, 文字)}：被判定为页眉页脚的文本框。"""
    pages_of = defaultdict(set)
    for page in pages:
        for box in page["boxes"]:
            pages_of[box["text"]].add(page["page"])
    found = set()
    for page in pages:
        for box in page["boxes"]:
            y = min(point[1] for point in box["box"]) / page["height"]
            near_edge = y < EDGE or y > 1 - EDGE
            if near_edge and (len(pages_of[box["text"]]) >= 2 or PAGE_NUMBER.match(box["text"])):
                found.add((page["page"], box["text"]))
    return found


if __name__ == "__main__":
    pages = pdf_demo.load_ocr(use_cls=False)
    furniture = find_furniture(pages)
    print(f"识别出 {len(furniture)} 个页眉页脚：{sorted(furniture)}")
    cleaned = [{**page, "boxes": [b for b in page["boxes"] if (page["page"], b["text"]) not in furniture]}
               for page in pages]
    layout_demo.HEADER, layout_demo.FOOTER = 0, 1  # 关掉写死的阈值，只靠上面的规则
    paragraphs = layout_demo.to_paragraphs(cleaned)
    print(f"版面还原得到 {len(paragraphs)} 段")
    layout_demo.compare(html_demo.article_paragraphs(html_demo.fetch_html()), paragraphs)
