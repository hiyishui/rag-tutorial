"""第八章第一节练习 1 参考答案：换三种方式把正文分成行，统计每份文件切出的条数和条号写法。

A get_text("\\n")：每个标签处都断行；B 逐个取 <p>：一个 <p> 一行；C 本项目的 page_lines：只在块级标签和 <br> 处断行。
运行（在 code/project/ 目录下，先运行过 main.py fetch）：uv run python exercises/work_20_line_breaks.py
"""

import re
import sys
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402


def clean(lines):
    lines = (re.sub(r"\s+", " ", line.replace("\u3000", " ")).strip() for line in lines)
    return [line for line in lines if line]


def by_get_text(path):
    container = next(c for s in dp.CONTAINERS if (c := BeautifulSoup(path.read_bytes(), "html.parser").select_one(s)))
    return clean(container.get_text("\n").splitlines())


def by_p(path):
    container = next(c for s in dp.CONTAINERS if (c := BeautifulSoup(path.read_bytes(), "html.parser").select_one(s)))
    return clean(p.get_text() for p in container.find_all("p"))


def summary(lines):
    """切出的条数，以及各种条号写法各有几处。"""
    styles = Counter(dp.article_style(m) for line in lines if (m := dp.ARTICLE.match(line)))
    return f"{len(dp.split_articles(lines))} 条（{'、'.join(f'{k} {v}' for k, v in styles.items()) or '无'}）"


if __name__ == "__main__":
    print(f"{'#':>2} {dp.pad('简称', 24)}{dp.pad('A get_text(换行)', 34)}{dp.pad('B 逐个取 <p>', 26)}C 块级换行")
    for source in dp.load_sources():
        path = dp.raw_path(source, 0) if source["pages"] else None
        if path is None or path.suffix == ".pdf":  # 第 10 份是 PDF（第八章第二节补上的来源），不是 HTML，不参加比较
            continue
        results = [summary(by_get_text(path)), summary(by_p(path)), summary(dp.page_lines(path)[1])]
        if len(set(results)) > 1:  # 只列三种方式结果不同的文件
            print(f"{source['id']:>2} {dp.pad(source['short'], 24)}{dp.pad(results[0], 34)}{dp.pad(results[1], 26)}{results[2]}")
