"""第九章第三节实验：计算工具算得对不对，模型能不能选对工具、读对参数？

1. 退休时间工具和官方对照表比对：data/project/retirement_table.json 从三张对照表里各抄了几行，共 24 行；
2. 规划节点（agent.py 的 plan）在评测集 50 题和 8 道退休题上选工具、读参数。程序按模型读出的参数算出的结果，
   和按正确参数算出的一字不差才算对；不该计算的题，程序没有计算才算对。比较两种写法：先写 need 再选工具，和直接选工具。
8 道退休题按对照表里的行编写，第 29_workflow.py 也用它们。
模型的输出缓存在 data/project/cache/29_plan.json 和 29_plan_no_need.json。第一次运行约 4 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/29_tools.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import agent as ag  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import tools  # noqa: E402

GOLD = {28: tools.compensation(44), 29: tools.compensation(24, 8000, illegal=True),  # 评测集里该用工具的 4 题，按正确参数算出的结果
        30: tools.compensation(180, 40000, 10000), 33: tools.annual_leave_pay(200, 3)}
RETIRE = [  # 编号，问题，出生年、月，原法定退休年龄，问的是退休年龄（age）、退休时间（date）还是延迟几个月（delay）
    (101, "我是男职工，1970 年 5 月出生，延迟退休以后哪年哪月退休？", 1970, 5, 60, ["date"]),
    (102, "我 1976 年 9 月出生，男，法定退休年龄是多少？", 1976, 9, 60, ["age"]),
    (103, "我是女职工，原法定退休年龄 55 岁，1971 年 9 月出生，延迟退休后几岁退休？", 1971, 9, 55, ["age"]),
    (104, "我是女工人，原来 50 岁退休，1978 年 11 月出生，现在多少岁能退休、哪年退休？", 1978, 11, 50, ["age", "date"]),
    (105, "1965 年 5 月出生的男职工，什么时候退休？", 1965, 5, 60, ["date"]),
    (106, "我 1980 年 12 月出生，女，原来 50 岁退休，延迟后几岁退休？", 1980, 12, 50, ["age"]),
    (107, "我爸是 1968 年 9 月出生的男职工，他延迟退休后多少岁退休？", 1968, 9, 60, ["age"]),
    (108, "我是 1974 年 4 月出生的男职工，退休年龄延迟了几个月？", 1974, 4, 60, ["delay"])]


def load_table():
    return json.loads(config.RETIREMENT_TABLE.read_text(encoding="utf-8"))


def retire_items():
    """8 道退休题，格式同评测集。关键点取自对照表，不用工具算的结果，两者互相独立。"""
    rows = {(r["category"], tuple(r["birth"])): r for r in load_table()["rows"]}
    items = []
    for qid, question, year, month, age, asks in RETIRE:
        r = rows[(tools.RETIREMENT[age][0], (year, month))]
        points = {"age": f"{r['age']}|{r['age'].replace('岁', '周岁')}", "date": f"{r['retire'][0]}年{r['retire'][1]}月",
                  "delay": f"{r['delay']}个月"}
        items.append({"id": qid, "type": "计算", "question": question, "keypoints": [points[a] for a in asks],
                      "evidence": ["《国务院关于渐进式延迟法定退休年龄的办法》第一条"], "reference": ""})
    return items


def no_need():
    """不写 need、直接选工具的提示词和 Schema。"""
    schema = json.loads(json.dumps(ag.PLAN_SCHEMA))
    del schema["properties"]["need"]
    schema["required"].remove("need")
    return ag.PLAN.replace(ag.NEED, ""), schema


if __name__ == "__main__":
    table = load_table()
    print(f"== 1. 退休时间工具和对照表比对（{len(table['rows'])} 行）==")
    by_category = {}
    for r in table["rows"]:
        age = next(a for a, (c, _, _) in tools.RETIREMENT.items() if c == r["category"])
        delay, new_age, retire = tools.delayed(*r["birth"], age)
        same = (delay == r["delay"] and tools.age_text(new_age).replace(" ", "") == r["age"]
                and [retire // 12, retire % 12 + 1] == r["retire"])
        by_category.setdefault(r["category"], []).append(same)
    for category, same in by_category.items():
        print(f"{dp.pad(category, 34)}{sum(same)}/{len(same)} 行一致")
    print("例：" + tools.retirement(1970, 5, 60)[0])

    items = ev.load_eval_set() + retire_items()
    gold = GOLD | {qid: tools.retirement(year, month, age) for qid, _, year, month, age, _ in RETIRE}
    variants = {"先写 need": (ag.PLAN, ag.PLAN_SCHEMA, "29_plan"), "直接选工具": (*no_need(), "29_plan_no_need")}
    should = [x for x in items if x["id"] in gold]
    print(f"\n== 2. 规划节点选工具、读参数（应该计算的 {len(should)} 题，不该计算的 {len(items) - len(should)} 题）==")
    print(dp.pad("写法", 12) + dp.pad("应该计算的算对了", 18, True) + dp.pad("不该计算的算了", 16, True))
    plans = {}
    for name, (prompt, schema, cache) in variants.items():
        plans[name] = ev.cached(cache, items, lambda x: {"id": x["id"], "plan": ag.json_chat(
            prompt.format(question=x["question"]), "plan", schema)})
        right = sum(ag.call_tool(p["plan"]) == gold[x["id"]] for x, p in zip(items, plans[name]) if x["id"] in gold)
        wrong = sum(ag.call_tool(p["plan"]) is not None for x, p in zip(items, plans[name]) if x["id"] not in gold)
        print(dp.pad(name, 12) + dp.pad(f"{right}/{len(should)}", 18, True) + dp.pad(f"{wrong}/{len(items) - len(should)}", 16, True))
    for name, rows in plans.items():
        for x, p in zip(items, rows):
            if ag.call_tool(p["plan"]) != gold.get(x["id"]):
                plan = p["plan"]
                args = {k: plan[k] for k in ag.PARAMS.get(plan["tool"], []) if plan[k] is not None}
                print(f"  {name}｜[{x['id']}] {x['question']}｜" + (f"need：{plan['need']}｜" if "need" in plan else "")
                      + f"tool：{plan['tool']}" + (f"｜参数：{json.dumps(args, ensure_ascii=False)}" if args else ""))

    print("\n== 3. 规划节点的输出（第 30 题，先写 need）==")
    print(json.dumps(next(p["plan"] for p in plans["先写 need"] if p["id"] == 30), ensure_ascii=False))
