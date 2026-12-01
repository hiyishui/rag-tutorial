"""第六章第一节示例：用大模型当评判，检查回答是否忠实于资料，并和作者的人工标注对照。

data/C6/faithfulness_labels.json 存着 41 题的 RAG 回答和闭卷回答（共 82 个），以及作者按同一套口径做的标注。
评判模型用和生成相同的 qwen3:8b，按 JSON Schema 输出：先列出无依据的说法，再给结论。
结论有两种取法：用模型自己给的结论；由程序根据列表判定（列出了无依据的说法就算无依据）。
默认关闭思考，82 个回答本机约 2 分钟；加 --think 打开思考，约 13 分钟。
运行（在项目根目录）：uv run python code/C6/16_llm_judge.py [--think]
"""

import json
import sys
import time
from collections import Counter
from importlib import import_module

es = import_module("16_eval_set")
qt, pad = es.gen.qt, es.pad
LABELS = es.ROOT / "data" / "C6" / "faithfulness_labels.json"
THINK = {"reasoning_effort": "medium"}  # qwen3 只分开、关两档，Ollama 把 none 以外的取值都当作打开思考
JUDGE = ("你是严格的审核员，检查回答里的说法是否都有资料依据。判断口径：\n"
         "1. 回答里关于法律规定的每个说法，都要能在资料里找到，或由资料直接推出（包括简单计算）；\n"
         "2. 资料以外的内容，即使是常识或其他法规里的正确规定，也算无依据；"
         "但把问题里的日常说法对应到资料里的概念（如“国庆节”对应“法定休假日”），不算无依据；\n"
         "3. “资料中没有……”这类说明，说的是具体内容而资料里明明有，算无依据；说法笼统的不检查；\n"
         "4. 只看内容，不看引用编号标得对不对。\n"
         "先在 unsupported 里逐条列出无依据的说法（都有依据就给空列表），再在 verdict 里给出结论。\n\n"
         "<资料>\n{context}\n</资料>\n\n问题：{question}\n回答：{answer}")
SCHEMA = {"type": "object",
          "properties": {"unsupported": {"type": "array", "items": {"type": "string"}},
                         "verdict": {"type": "string", "enum": ["有依据", "无依据"]}},
          "required": ["unsupported", "verdict"], "additionalProperties": False}


def judge(question, context, answer, think=False):
    """让评判模型检查一个回答，返回 {"unsupported": [...], "verdict": "有依据" 或 "无依据"}。"""
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": JUDGE.format(context=context, question=question, answer=answer)}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "judge", "schema": SCHEMA}},
        **(THINK if think else qt.EXTRA))
    return json.loads(resp.choices[0].message.content)


def by_list(result):
    """程序判定：列出了无依据的说法就是无依据。"""
    return "无依据" if result["unsupported"] else "有依据"


def load_labels():
    """展开成 82 条：（题目，回答来源，回答，作者标注，作者的说明）。"""
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    return [(q, a["source"], a["answer"], a["label"], a["note"]) for q in data for a in q["answers"]]


def confusion(pairs):
    """作者标注 × 评判结论的 2×2 表（不含拿不准），以及一致率、找出了几个无依据的回答。"""
    clear = [(label, verdict) for label, verdict in pairs if label != "拿不准"]
    count = Counter(clear)
    print(f"{pad('', 16)}{pad('评判：有依据', 14, True)}{pad('评判：无依据', 14, True)}")
    for label in ["有依据", "无依据"]:
        print(f"{pad('作者：' + label, 16)}{count[label, '有依据']:>14}{count[label, '无依据']:>14}")
    agree = count["有依据", "有依据"] + count["无依据", "无依据"]
    print(f"一致率 {agree}/{len(clear)} = {agree / len(clear):.1%}；"
          f"作者标为无依据的 {count['无依据', '有依据'] + count['无依据', '无依据']} 个，评判找出 {count['无依据', '无依据']} 个；"
          f"作者标为有依据的 {count['有依据', '有依据'] + count['有依据', '无依据']} 个，评判误判 {count['有依据', '无依据']} 个")


if __name__ == "__main__":
    think = "--think" in sys.argv
    rows = load_labels()
    start = time.perf_counter()
    results = [judge(q["question"], q["context"], answer, think) for q, _, answer, _, _ in rows]
    seconds = time.perf_counter() - start

    print(f"== 1. 作者标注（评判模型{'打开' if think else '关闭'}思考，{len(rows)} 个回答用时 {seconds:.0f} s）==")
    for source in ["RAG", "闭卷"]:
        count = Counter(label for _, s, _, label, _ in rows if s == source)
        print(f"{source}：有依据 {count['有依据']}，无依据 {count['无依据']}，拿不准 {count['拿不准']}")

    print("\n== 2. 评判和作者标注对照（不含拿不准的回答）==")
    print("【结论用模型自己给的 verdict】")
    confusion([(label, r["verdict"]) for (_, _, _, label, _), r in zip(rows, results)])
    print("【结论由程序根据列表判定】")
    confusion([(label, by_list(r)) for (_, _, _, label, _), r in zip(rows, results)])
    mismatch = sum(r["verdict"] != by_list(r) for r in results)
    print(f"列表和结论对不上（列出了无依据的说法，结论却是有依据，或者反过来）：{mismatch} 个")

    print("\n== 3. 两种回答里有依据的比例（程序判定，不含拿不准的回答）==")
    for source in ["RAG", "闭卷"]:
        pairs = [(label, by_list(r)) for (_, s, _, label, _), r in zip(rows, results) if s == source and label != "拿不准"]
        print(f"{source}：作者标注 {sum(a == '有依据' for a, _ in pairs)}/{len(pairs)}，评判 {sum(v == '有依据' for _, v in pairs)}/{len(pairs)}")

    print("\n== 4. 程序判定和作者不一致的回答 ==")
    for (q, source, answer, label, note), r in zip(rows, results):
        if label != "拿不准" and label != by_list(r):
            print(f"第 {q['id']} 题（{source}）{q['question']}\n  回答：{answer}\n  作者：{label}{'，' + note if note else ''}\n"
                  f"  评判：{by_list(r)}{'，列出 ' + '；'.join(r['unsupported']) if r['unsupported'] else ''}")

    print("\n== 5. 拿不准的回答，评判怎么判（程序判定）==")
    for (q, source, _, label, _), r in zip(rows, results):
        if label == "拿不准":
            print(f"第 {q['id']} 题（{source}）{by_list(r)}{'，列出 ' + '；'.join(r['unsupported']) if r['unsupported'] else ''}")
