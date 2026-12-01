"""第八章第二节练习 2 参考答案：同一批依据，换一个日期，是否有效可能不同。

用记录里的施行日期（effective）和废止信息（repealed），看 5 个典型请求的依据在两个日期是否有效。
只能看到法规什么时候施行、哪一款什么时候废止：laws.jsonl 只收现行文字，修改以前的旧文字没有收录。
比如劳动合同法第五十七条等 4 条现在的文字 2013 年 7 月 1 日才施行，更早的日期这里判断不了。
运行（在 code/project/ 目录下，读仓库里的 laws.jsonl）：uv run python exercises/work_21_in_force.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402

DAYS = ["2025-06-01", "2026-12-01"]


def status(record, day, paragraph=None):
    """记录在 day 这一天的状态；给出 paragraph（第几款）时只看这一款。日期都是“YYYY-MM-DD”，可以直接按字符串比较。"""
    if record["effective"] > day:
        return f"未施行（{record['effective']} 起）"
    gone = [x for x in record.get("repealed", []) if x["date"] <= day and paragraph in (None, x["paragraph"])]
    if paragraph:
        return f"已废止（{gone[0]['date']} 起）" if gone else "有效"
    return "；".join(f"第 {x['paragraph']} 款已废止（{x['date']} 起）" for x in gone) or "有效"


if __name__ == "__main__":
    records = {(r["law"], r["label"]): r for r in map(json.loads, config.LAWS.read_text(encoding="utf-8").splitlines())}
    print(f"请求  {dp.pad('依据', 46)}{dp.pad(DAYS[0], 26)}{DAYS[1]}")
    for x in json.loads(config.TYPICAL.read_text(encoding="utf-8")):
        for kind, refs in (("", x["basis"]), ("要避开：", x.get("avoid", []))):
            for ref in refs:
                law, label, paragraph = re.match(r"《(.+)》(第.+?条)(第.+款)?$", ref).groups()
                r = records[(law, label)]
                number = dp.cn_number(paragraph[1:-1]) if paragraph else None
                first, second = (status(r, day, number) for day in DAYS)
                print(f"{x['id']:>4}  {dp.pad(kind + r['short'] + label + (paragraph or ''), 46)}{dp.pad(first, 26)}{second}")
