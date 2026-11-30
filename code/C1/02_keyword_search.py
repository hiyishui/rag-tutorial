"""第一章第二节示例：为什么不能只靠关键词查找——口语问法和法条用词往往对不上。

运行（在项目根目录）：uv run python code/C1/02_keyword_search.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # code/C1/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
LAWS = ["labor_law.txt", "overage_workers_rules.txt", "paid_leave_regulation.txt"]
ARTICLE = re.compile(r"^(第[一二三四五六七八九十百零]+条)")
HEADING = re.compile(r"^第[一二三四五六七八九十百零]+[章节]")

# 按“条”切块：每份法规的第 1 行是法规名，第 2 行是题注，从第 3 行起是正文
chunks = []
for name in LAWS:
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    for line in lines[2:]:
        if m := ARTICLE.match(line):
            chunks.append({"source": lines[0] + m.group(1), "text": line})
        elif chunks and line and not HEADING.match(line):
            chunks[-1]["text"] += "\n" + line
print(f"【建库】{len(LAWS)} 份法规，共 {len(chunks)} 条")

# 口语里的说法，以及法条里对应的正式说法
for keyword in ["加班费", "年假", "返聘", "延长工作时间", "年休假", "超过法定退休年龄"]:
    hits = [c["source"] for c in chunks if keyword in c["text"]]
    more = " ……" if len(hits) > 3 else ""
    print(f"【关键词：{keyword}】命中 {len(hits)} 条 {'、'.join(hits[:3])}{more}")
