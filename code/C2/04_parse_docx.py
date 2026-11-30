"""第二章第一节示例：解析 Word（DOCX）——按原顺序读段落和表格，处理合并单元格和并排的子表，把表格行转成句子。

数据：国家法律法规数据库提供的《全国人民代表大会常务委员会关于实施渐进式延迟法定退休年龄的决定》，
正文后有 4 个附件表格（data/C2/retirement_age_decision.docx）。

运行（在项目根目录）：uv run python code/C2/04_parse_docx.py
"""

import re
from collections import Counter
from pathlib import Path

from docx import Document
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]  # code/C2/xxx.py 向上两级是项目根目录
DOCX = ROOT / "data" / "C2" / "retirement_age_decision.docx"


def unique_cells(row):
    """合并单元格会按它横跨的格数在 row.cells 里重复出现，按底层的 XML 元素（_tc）去重。"""
    cells = []
    for cell in row.cells:
        if not cells or cell._tc is not cells[-1]._tc:
            cells.append(cell)
    return [cell.text.strip() for cell in cells]


def table_to_records(rows):
    """说明行（整行只有一句话）记下来；第一个多列的行是表头；表头里的空列把每行分成左右两条记录。"""
    note, header, records = None, None, []
    for cells in rows:
        cells = [re.sub(r"\s+", "", c) for c in cells]  # 去掉格内空白，如“年　份”→“年份”
        if len({c for c in cells if c}) == 1:
            note = next(c for c in cells if c)
            continue
        if header is None:
            header = cells
            continue
        if cells == header or len(cells) != len(header):  # 续表开头重复的表头；列数对不上的行
            continue
        group = {}
        for name, value in zip(header + [""], cells + [""]):
            if name:
                group[name] = value
            elif any(group.values()):  # 遇到空列（或行尾）：前面攒下的就是一条记录
                records.append(group)
                group = {}
            else:
                group = {}
    return note, records


def record_to_text(title, note, record):
    fields = "，".join(f"{name}为{value}" for name, value in record.items())
    return f"{title}{f'（{note}）' if note else ''}：{fields}。"


def parse_docx(path=DOCX):
    """按文档顺序产出 ("paragraph", 文字) 和 ("table_row", 句子)。续表沿用前一张表的标题和表头。"""
    title, blocks, rows = "", [], []
    for item in Document(path).iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.replace("\n", "").strip()
            if text:
                if rows:
                    blocks += table_blocks(title, rows)
                    rows = []
                title = text
                blocks.append(("paragraph", text))
        else:
            rows += [unique_cells(r) for r in item.rows]
    return blocks + table_blocks(title, rows)


def table_blocks(title, rows):
    note, records = table_to_records(rows)
    return [("table_row", record_to_text(title, note, r)) for r in records]


if __name__ == "__main__":
    doc = Document(DOCX)
    print("== 1. 只读 doc.paragraphs ==")
    table_chars = sum(len(text) for table in doc.tables for row in table.rows for text in unique_cells(row))
    texts = [p.text for p in doc.paragraphs if p.text.strip()]
    print(f"{len(doc.paragraphs)} 段（非空 {len(texts)} 段）；{len(doc.tables)} 张表格里的 {table_chars} 个字一个也没读到")

    print("\n== 2. 按文档顺序读段落和表格（iter_inner_content）==")
    sequence = []
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            if item.text.strip():
                sequence.append(item.text.strip()[:12])
        else:
            sequence.append(f"[表格 {len(item.rows)}×{len(item.columns)}]")
    print(" / ".join(sequence[-14:]))

    print("\n== 3. 合并单元格：直接读 row.cells 与按 _tc 去重 ==")
    row = doc.tables[0].rows[2]
    print(f"row.cells：{len(row.cells)} 格 {[c.text for c in row.cells]}")
    print(f"去重后：  {len(unique_cells(row))} 格 {unique_cells(row)}")
    print(f"第 1 行（说明行）去重后：{unique_cells(doc.tables[0].rows[0])}")

    print("\n== 4. 表格转成句子 ==")
    blocks = parse_docx()
    sentences = [text for kind, text in blocks if kind == "table_row"]
    print(f"段落 {len(blocks) - len(sentences)} 个，表格记录 {len(sentences)} 条：")
    for title, count in Counter(text.split("：")[0].split("（")[0] for text in sentences).items():
        print(f"  {title} {count} 条")
    print("首尾两条：")
    for text in [sentences[0], sentences[-1]]:
        print(f"  {text}")
    hits = [text for text in sentences if "出生时间为1970年3月" in text]
    print(f"包含“出生时间为1970年3月”的记录 {len(hits)} 条：")
    for text in hits:
        print(f"  {text}")
