"""第二章第一节示例：把 OCR 文本框还原成正文——去页眉页脚、按栏排序、合并段落，再和 HTML 版逐字对比。

依赖前两个脚本：04_parse_pdf.py 提供 OCR 结果（有缓存读缓存，没有就现场识别），
04_parse_html.py 提供同一部规定的网页版正文，作为对比基准。

运行（在项目根目录）：uv run python code/C2/04_pdf_layout.py
"""

import difflib
import re
import statistics
from importlib import import_module

pdf_demo = import_module("04_parse_pdf")
html_demo = import_module("04_parse_html")

HEADER, FOOTER = 0.09, 0.912  # 页眉在此比例之上、页脚在此比例之下（占页高），按这份公报的版式确定


def to_lines(page):
    """把每个文本框换成 (x0, y0, x1, y1, 文字)，同时丢掉页眉、页脚区域里的框。"""
    lines = []
    for b in page["boxes"]:
        xs, ys = [p[0] for p in b["box"]], [p[1] for p in b["box"]]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        if y1 > HEADER * page["height"] and y0 < FOOTER * page["height"]:
            lines.append((x0, y0, x1, y1, b["text"]))
    return lines


def column_of(line, mid):
    x0, _, x1, _, _ = line
    return "full" if x0 < mid < x1 else ("left" if x1 <= mid else "right")


def reading_order(lines, width):
    """跨过页面中线的是通栏（标题、题注）。通栏把页面切成上下几段，每段先读左栏、再读右栏。"""
    mid = width / 2
    full = sorted((ln for ln in lines if column_of(ln, mid) == "full"), key=lambda ln: ln[1])
    ordered, top = [], -1
    for bar in full + [None]:
        bottom = bar[1] if bar else float("inf")
        band = [ln for ln in lines if column_of(ln, mid) != "full" and top <= ln[1] < bottom]
        for col in ("left", "right"):
            ordered += sorted((ln for ln in band if column_of(ln, mid) == col), key=lambda ln: ln[1])
        if bar:
            ordered.append(bar)
            top = bar[1]
    return ordered


def to_paragraphs(pages):
    """按阅读顺序把行接起来：缩进的行开启新段落；遇到第二个标题（下一部法规）就停止。"""
    paragraphs, titles = [], 0
    for page in pages:
        mid = page["width"] / 2
        lines = reading_order(to_lines(page), page["width"])
        left_edge = {}
        for ln in lines:
            col = column_of(ln, mid)
            left_edge[col] = min(left_edge.get(col, ln[0]), ln[0])
        body_height = statistics.median(ln[3] - ln[1] for ln in lines)
        for ln in lines:
            col = column_of(ln, mid)
            is_title = col == "full" and ln[3] - ln[1] > 1.2 * body_height  # 字号明显大于正文的通栏行
            if is_title:
                titles += 1
                if titles == 2:
                    return paragraphs
            indented = ln[0] - left_edge[col] > body_height  # 行首比本栏左边界多出一个字以上：首行缩进
            if is_title or not paragraphs or indented:
                paragraphs.append(ln[4])
            else:
                paragraphs[-1] += ln[4]
    return paragraphs


def compare(truth, ocr, max_show=8):
    """去掉空白后逐字对比，列出所有不一致的地方。"""
    a, b = re.sub(r"\s+", "", "".join(truth)), re.sub(r"\s+", "", "".join(ocr))
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diffs = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    print(f"相似度 {matcher.ratio():.4f}；HTML 版 {len(a)} 字，OCR 版 {len(b)} 字，{len(diffs)} 处不一致")
    for tag, i1, i2, j1, j2 in diffs[:max_show]:
        print(f"  {tag:<7} 网页「{a[i1:i2][:40]}」→ OCR「{b[j1:j2][:40]}」  位置：…{a[max(0, i1 - 6):i1]}")


if __name__ == "__main__":
    truth = html_demo.article_paragraphs(html_demo.fetch_html())

    print("== 1. 版面还原（默认参数的 OCR 结果）==")
    paragraphs = to_paragraphs(pdf_demo.load_ocr())
    print(f"得到 {len(paragraphs)} 段（HTML 版 {len(truth)} 段）")
    for p in paragraphs[:4] + paragraphs[-1:]:
        print(f"  {p[:36]}{'…' if len(p) > 36 else ''}")

    print("\n== 2. 与 HTML 版逐字对比 ==")
    compare(truth, paragraphs)

    print("\n== 3. 关闭方向分类（use_cls=False）后重新识别，再对比 ==")
    paragraphs = to_paragraphs(pdf_demo.load_ocr(use_cls=False))
    print(f"得到 {len(paragraphs)} 段")
    compare(truth, paragraphs)
