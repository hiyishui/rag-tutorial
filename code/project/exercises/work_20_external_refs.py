"""第八章第一节练习 3 参考答案：条文里用书名号引用了哪些法规，哪些不在本项目的语料里。

只统计书名号里的法规名（如《中华人民共和国民事诉讼法》）；“依照劳动合同法第八十二条”这种不加书名号的写法不统计。
运行（在 code/project/ 目录下，先运行过 main.py fetch）：uv run python exercises/work_20_external_refs.py
"""

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402

if __name__ == "__main__":
    sources = dp.load_sources()
    names = {s["name"]: s for s in sources}
    cited = Counter()  # 被引用的法规 -> 引用它的条数
    citing = {}  # 被引用的法规 -> 一个引用它的例子
    for source in sources:
        if not source["pages"]:
            continue
        for number, text in dp.split_articles(dp.page_lines(dp.raw_path(source, 0))[1]):
            for law in sorted(set(re.findall(r"《([^》]+)》", text))):  # 排序：集合的遍历顺序每次运行可能不同
                if law != source["name"]:
                    cited[law] += 1
                    citing.setdefault(law, f"{source['short']}第{number}条")
    print(f"条文里书名号中的名称共 {len(cited)} 个（不算各份文件自己的名称）：")
    for law, n in cited.most_common():
        where = "语料里有" if law in names and names[law]["pages"] else "在计划里，但没找到来源" if law in names else "不在语料里"
        print(f"  {dp.pad(law, 64)}{n:>3} 条  {dp.pad(where, 24)}例：{citing[law]}")
