"""第二章第一节练习 1 参考答案：渲染倍率改成 1、1.5、3 时，版面还原的结果怎么变。

关闭方向分类；每个倍率首次运行要现场 OCR（每个约 3 秒），之后读缓存。
运行（在项目根目录）：uv run python code/C2/work_04_render_scale.py
"""

import statistics
from importlib import import_module

pdf_demo = import_module("04_parse_pdf")
layout_demo = import_module("04_pdf_layout")
html_demo = import_module("04_parse_html")

truth = html_demo.article_paragraphs(html_demo.fetch_html())
for scale in [1, 1.5, 2, 3]:
    pages = pdf_demo.load_ocr(scale=scale, use_cls=False)
    lines = sorted(layout_demo.to_lines(pages[0]), key=lambda ln: ln[1])
    heights = [ln[3] - ln[1] for ln in lines]
    raw_chars = sum(len(b["text"]) for page in pages for b in page["boxes"])
    print(f"== 倍率 {scale}：图片 {pages[0]['width']}×{pages[0]['height']}，OCR 共识别 {raw_chars} 个字 ==")
    print(f"第 1 页正文行高中位数 {statistics.median(heights)} 像素；标题、题注第一行的框高：{heights[0]}、{heights[1]}")
    paragraphs = layout_demo.to_paragraphs(pages)
    print(f"版面还原得到 {len(paragraphs)} 段")
    layout_demo.compare(truth, paragraphs, max_show=2)
    print()
