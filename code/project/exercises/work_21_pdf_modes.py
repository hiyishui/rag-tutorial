"""第八章第二节练习 3 参考答案：pypdf 的两种提取模式，各有什么线索能把折行接回段落？

默认的 plain 模式按文字流输出；layout 模式按版面排布输出，保留缩进。pdf_lines() 用的是 layout 模式加首行缩进。
这里在 plain 模式上试两种分段办法，和 pdf_lines() 的结果比较。
运行（在 code/project/ 目录下，先运行过 main.py fetch）：uv run python exercises/work_21_pdf_modes.py
"""

import sys
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402


def lines_of(path, mode):
    """逐页提取，去掉空行和页码行。"""
    lines = [line for page in PdfReader(path).pages for line in page.extract_text(extraction_mode=mode).splitlines()]
    return [line for line in lines if line.strip() and not dp.PAGE_NUMBER.match(line)]


def join(lines, starts_new):
    """starts_new(上一行, 这一行) 为真时另起一段，否则接到上一段后面；最后按 pdf_lines() 的办法清理空格和括号。"""
    paragraphs = []
    for k, line in enumerate(lines):
        if not paragraphs or starts_new(lines[k - 1], line):
            paragraphs.append(line)
        else:
            paragraphs[-1] += line
    return [p.replace(" ", "").replace("\u3000", " ").replace("(", "（").replace(")", "）").strip() for p in paragraphs]


if __name__ == "__main__":
    path = dp.raw_path(next(s for s in dp.load_sources() if s["id"] == 10), 0)
    plain, layout = lines_of(path, "plain"), lines_of(path, "layout")
    print("== plain 模式的前 4 行 ==\n" + "\n".join(repr(line) for line in plain[:4]))
    print("== layout 模式的前 4 行 ==\n" + "\n".join(repr(line) for line in layout[:4]))

    expected = dp.pdf_lines(path)
    trials = {
        "plain，上一行以空格结尾就另起一段": join(plain, lambda prev, line: prev.endswith(" ")),
        "plain，遇到“第X条”才另起一段": join(plain, lambda prev, line: bool(dp.ARTICLE.match(line.strip()))),
    }
    indented = sum(line.startswith(" ") for line in layout)
    print(f"\n两种模式都是 {len(plain)} 行；pdf_lines() 得到 {len(expected)} 段（layout 模式里有缩进的行：{indented} 行）")
    for name, result in trials.items():
        merged = [p[:12] for p in result if p not in expected]
        print(f"{name}：{len(result)} 段，" + ("和 pdf_lines() 完全一致" if result == expected else f"并错的段：{merged}"))
