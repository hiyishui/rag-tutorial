"""第八章第七节练习 2 参考答案：刚聊过别的话题，再问一个完整的新问题，改写会不会把它改坏？在提示词里加一句限制管不管用？

对话历史是一轮加班费（dialogues.json 第 1 段对话的第一轮），取自实验 26_dialogues.py 的缓存，要先运行那个实验。
把评测集里 42 道有答案的题逐一当作下一句话，每题都只接在这一轮后面，互不累积。
第 1、2 部分用 conversation.py 的改写提示词：看改动了哪些题，检索的 Recall@5 有没有变。
第 3 部分在提示词里加一句限制，再看这 42 题，以及它对 12 个追问的影响（追问的历史同样取自缓存）。
只改写和检索，不生成回答；约 4 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_26_complete_questions.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import conversation as cv  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import retrieval as rt  # noqa: E402

STRICT = cv.CONDENSE.replace("新问题本身已经完整时", "只补上对话里出现过的内容，不要加入对话里没有的法规名、条号或答案，"
                             "也不要改动新问题里已有的说法。新问题本身已经完整时")


def complete_questions(conv, items, history):
    """每题都接在同一段历史后面改写，再分别用原题和改写后的问题检索。返回 [(题, 改写后, 原题的 Recall@5, 改写后的 Recall@5)]。"""
    results = []
    for x in items:
        conv.history = list(history)
        standalone = conv.condense(x["question"])
        recall = [ev.recall_at(ev.ranks_of([i for i, _ in conv.retrieve(x["question"], q)["hits"]], ev.slots(x)))
                  for q in (x["question"], standalone)]
        results.append((x, standalone, *recall))
    return results


def follow_ups(conv, dialogues, rows):
    """12 个追问，历史是缓存里上一轮的（改写后的问题, 回答）。返回 {编号: (改写后, 前 5 条里有没有依据)}。"""
    results = {}
    for d in dialogues:
        for n, t in enumerate(d["turns"][1:], 2):
            prev = rows[f"{d['id']}-{n - 1}"]
            conv.history = [(prev["standalone"], cv.strip_citations(prev["answer"]))]
            standalone = conv.condense(t["question"])
            hits = [i for i, _ in conv.retrieve(t["question"], standalone)["hits"]]
            results[f"{d['id']}-{n}"] = (standalone, all(any(i in hits for i in slot) for slot in ev.slots(t)))
    return results


def added_numbers(question, standalone):
    """改写后多出来的条号：用户原话里没有，改写时加上的。"""
    return sorted(set(rt.parse(standalone)[1]) - set(rt.parse(question)[1]))


if __name__ == "__main__":
    items = [x for x in ev.load_eval_set() if x["type"] != "无答案"]
    dialogues = json.loads(config.DIALOGUES.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in json.loads((config.CACHE / "26_dialogues.json").read_text(encoding="utf-8"))["改写 + 沿用"]}
    history = [(rows["1-1"]["standalone"], cv.strip_citations(rows["1-1"]["answer"]))]
    conv = cv.Conversation(rt.Retriever())
    print(f"对话历史（改写时看到的样子，回答只取前 200 字）：\n用户：{history[0][0]}\n助手：{history[0][1][:200]}\n")

    results = complete_questions(conv, items, history)
    changed = [(x, s) for x, s, *_ in results if s != x["question"]]
    print(f"== 1. {len(items)} 题中改写改动了 {len(changed)} 题 ==")
    for x, s in changed:
        marks = (["混进了加班"] if "加班" in s and "加班" not in x["question"] else []) + \
                ([f"加了条号 {'、'.join(map(str, added_numbers(x['question'], s)))}"] if added_numbers(x["question"], s) else [])
        print(f"[{x['id']}]{''.join(f'（{m}）' for m in marks)} {x['question']}\n    → {s}")

    print("\n== 2. 检索的 Recall@5 ==")
    print(f"原题：{sum(r[2] for r in results) / len(results):.3f}；改写后：{sum(r[3] for r in results) / len(results):.3f}")
    print("改写后变差的题：" + "、".join(f"第 {x['id']} 题（{a:.2f} → {b:.2f}）" for x, _, a, b in results if b < a))

    before = follow_ups(conv, dialogues, rows)
    cv.CONDENSE = STRICT
    strict = complete_questions(conv, items, history)
    after = follow_ups(conv, dialogues, rows)
    print("\n== 3. 提示词里加一句“只补上对话里出现过的内容，不要加入对话里没有的法规名、条号或答案……” ==")
    print(f"完整的问题：改动了 {sum(s != x['question'] for x, s, *_ in strict)} 题，"
          f"Recall@5 {sum(r[3] for r in strict) / len(strict):.3f}；"
          "仍然加了条号的：" + ("、".join(f"第 {x['id']} 题" for x, s, *_ in strict if added_numbers(x["question"], s)) or "没有"))
    print(f"12 个追问，前 5 条里有依据：原来的提示词 {sum(ok for _, ok in before.values())}/12，"
          f"加了限制 {sum(ok for _, ok in after.values())}/12")
    for key in before:
        if before[key][1] != after[key][1]:
            print(f"[{key}] 原来：{before[key][0]}（{'✓' if before[key][1] else '✗'}）\n"
                  f"       加了限制：{after[key][0]}（{'✓' if after[key][1] else '✗'}）")
