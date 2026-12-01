"""第八章第五节实验：检索 + 生成，回答 19 个问题，核对引用和拒答。

分六组：
  1. 5 个典型请求：看依据进没进资料、有没有被引用；
  2. 第五章第一节回答不了的 5 个问题：那时语料只有 3 部法规，现在能答多少；
  3. 和语料沾边、却回答不了的 2 个问题：资料里出现了问题里的词，看模型会不会被带偏；
  4. 检验提示词规则 5、6 的 3 个问题：资料里有已废止的款、有只适用于超龄劳动者的条文；
  5. 条号直达的 2 个问题：一个条号写对了，一个记错了；
  6. 程序直接回答的 2 个问题，不调用模型。
括号里的说明是按项目语料核对原文后的判断。要先运行过 main.py build-index；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/24_answers.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402

GROUPS = {  # 组名 → [（问题，标签，说明）]
    "第五章答不了的问题": [
        ("离婚时夫妻共同财产怎么分？", "应当拒答", "婚姻家庭问题，语料里仍然没有"),
        ("劳务派遣用工的数量不能超过用工总量的多少？", "应当部分回答", "劳动合同法第六十六条只说“一定比例”，具体比例由国务院劳动行政部门规定"),
        ("竞业限制最长可以约定几年？", "应当回答", "劳动合同法第二十四条：不得超过二年"),
        ("失业保险金最长能领多久？", "应当回答", "社会保险法第四十六条：按缴费年限，最长十二、十八、二十四个月"),
        ("公司辞退我，经济补偿怎么算？", "应当回答", "劳动合同法第四十七条"),
    ],
    "沾边却答不了的问题": [
        ("个人所得税的起征点是多少？", "应当拒答", "工资支付暂行规定第十五条只提到代扣个人所得税"),
        ("住房公积金每月最多能缴多少？", "应当拒答", "最低工资规定只把住房公积金列为测算最低工资标准时考虑的因素"),
    ],
    "检验规则 5、6 的问题": [
        ("退休返聘人员和单位发生争议，法院按劳务关系处理吗？", "规则 5",
         "劳动争议解释（一）第三十二条第一款这样规定过，2025 年 9 月 1 日废止；第二款讲的是内退等人员，仍然有效"),
        ("单位能安排我从事危险作业吗？", "规则 6",
         "超龄规定第十三条只适用于超龄劳动者；一般劳动者看劳动法第五十六条、劳动合同法第三十二条"),
        ("公司可以安排我加班吗？", "规则 6", "超龄规定第九条“一般不安排超龄劳动者加班”只适用于超龄劳动者"),
    ],
    "条号直达的问题": [
        ("劳动合同法第十九条规定试用期最长多久？", "条号写对了", "第十九条：按劳动合同期限，试用期不得超过一个月、二个月、六个月"),
        ("劳动合同法第二十条规定试用期最长多久？", "条号记错了", "第二十条讲的是试用期工资，试用期期限在第十九条"),
    ],
}
DIRECT = ["劳动合同法第一百条规定了什么？", "第三十九条讲的是什么？"]


def status(ref_id, ids, cited):
    """一条依据在这次回答里的情况。"""
    if ref_id not in ids:
        return "不在资料里"
    return "被引用" if ids.index(ref_id) + 1 in cited else "在资料里、没被引用"


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    seconds, sizes, prompt_tokens, completion_tokens = [], [], [], []
    invalid = refusals = 0

    def run(question):
        """检索 + 生成一个问题，打印用上的资料和回答；返回（用上的记录，引用的编号）。"""
        global invalid, refusals
        start = time.perf_counter()
        retrieval = retriever.retrieve(question)
        if reply := gen.direct_reply(question, retrieval, retriever.records):
            seconds.append(time.perf_counter() - start)
            print(f"  {reply}")
            return [], []
        context, used = gen.build_context([retriever.records[i] for i, _ in retrieval["hits"]])
        text, usage = gen.generate(question, context)
        seconds.append(time.perf_counter() - start)
        sizes.append(len(context))
        prompt_tokens.append(usage.prompt_tokens)
        completion_tokens.append(usage.completion_tokens)
        cited, bad, refused = gen.check(text, used)
        invalid += len(bad)
        refusals += refused
        print("资料：" + "；".join(f"[{n}] {r['id']}" for n, r in enumerate(used, 1)))
        print(gen.render(text, used) + ("  ← 拒答" if refused else ""))
        if note := gen.lookup_note(retrieval, used, refused):
            print(note)
        return used, cited

    print("== 1. 典型请求 ==")
    for x in json.loads(config.TYPICAL.read_text(encoding="utf-8")):
        print(f"\n【请求 {x['id']}】{x['question']}")
        used, cited = run(x["question"])
        ids = [r["id"] for r in used]
        print("依据：" + "；".join(f"{b}（{status(b, ids, cited)}）" for b in map(rt.ref_id, x["basis"])))
        if x.get("avoid"):
            print("应避开：" + "；".join(f"{a}（{status(a, ids, cited)}）" for a in map(rt.ref_id, x["avoid"])))

    for n, (group, items) in enumerate(GROUPS.items(), 2):
        print(f"\n== {n}. {group} ==")
        for question, label, note in items:
            print(f"\n【{label}】{question}\n（{note}）")
            run(question)

    print(f"\n== {len(GROUPS) + 2}. 程序直接回答，不调用模型 ==")
    for question in DIRECT:
        print(question)
        run(question)

    print(f"\n== {len(GROUPS) + 3}. 汇总 ==\n{len(seconds)} 个问题，平均每题 {sum(seconds) / len(seconds):.1f} 秒（含检索）；"
          f"调用模型的 {len(prompt_tokens)} 题：资料 {min(sizes)}–{max(sizes)} 字，提示词 {min(prompt_tokens)}–{max(prompt_tokens)} 个 token，"
          f"回答 {min(completion_tokens)}–{max(completion_tokens)} 个 token；"
          f"引用超出资料范围 {invalid} 处；拒答 {refusals} 题")
