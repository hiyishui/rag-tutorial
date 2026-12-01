"""第九章第一节练习 2 参考答案：多轮对话里，什么时候改写追问？（第八章第七节留下的问题）

三种做法，都用第八章第七节的改写提示词：
  总是改写：Conversation 的做法，有历史就改写；
  需要时才改写：问题以“那”开头、以“呢”结尾、含“这期间”“这条”“它”之类的指代，或者不超过 MAX_LEN 个字，才改写，否则用原话检索；
  原话 + 改写：原话和改写后的问题各取 20 条候选，合并，用改写后的问题重排（问题里有条号的同“总是改写”）。
两类问题：评测集里 42 道完整的题，都接在对话 1 第一轮“周末加班没有调休，加班费怎么算？”后面（同第八章第七节练习 2）；
dialogues.json 的 12 个追问，改写结果取自实验 26_dialogues.py 的缓存（“改写 + 沿用”），要先运行那个实验。
只看检索的前 5 条。42 道题的改写结果缓存在 data/project/cache/27_condense.json；第一次运行约 3 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_27_condense.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import conversation as cv  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import query as qu  # noqa: E402
from modules import retrieval as rt  # noqa: E402

CACHE = config.CACHE / "27_condense.json"
MARKERS = ("这期间", "这条", "这个", "这种", "这些", "它", "他们", "她们", "因此", "上述", "该")
MAX_LEN = 8  # 不超过这么多字的问题，也算要结合前文；改成 0 就去掉这一条（练习 2 的后半）


def needs_context(question):
    """粗略判断问题要不要结合前文才看得懂。"""
    return (question.startswith("那") or question.rstrip("？?").endswith("呢") or any(m in question for m in MARKERS)
            or len(question) <= MAX_LEN)


def top5(conv, base, method, question, standalone):
    """三种做法各自检索到的前 5 条。"""
    if method == "需要时才改写" and not needs_context(question):
        standalone = question
    if method == "原话 + 改写" and standalone != question and not rt.parse(question)[1]:
        candidates = qu.fuse(*([i for i, _ in base.hybrid(q)] for q in (question, standalone)))
        return [i for i, _ in base.rerank(standalone, candidates)[:cv.K]]
    return [i for i, _ in conv.retrieve(question, standalone)["hits"]]


if __name__ == "__main__":
    base = rt.Retriever()
    conv = cv.Conversation(base)
    rows = {r["id"]: r for r in json.loads((config.CACHE / "26_dialogues.json").read_text(encoding="utf-8"))["改写 + 沿用"]}
    history = [(rows["1-1"]["standalone"], cv.strip_citations(rows["1-1"]["answer"]))]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    complete = [x for x in ev.load_eval_set() if x["evidence"]]
    for x in complete:
        if x["question"] not in cache:
            conv.history = list(history)
            cache[x["question"]] = conv.condense(x["question"])
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    follow_ups = [{"id": f"{d['id']}-{n}", **t, "standalone": rows[f"{d['id']}-{n}"]["standalone"]}
                  for d in json.loads(config.DIALOGUES.read_text(encoding="utf-8")) for n, t in enumerate(d["turns"], 1) if n > 1]

    print("== 1. 规则判断：要不要结合前文 ==")
    print(f"12 个追问判成要：{sum(needs_context(t['question']) for t in follow_ups)} 个；判成不要的："
          + "、".join(t["question"] for t in follow_ups if not needs_context(t["question"])))
    print(f"42 道完整的题判成要：{sum(needs_context(x['question']) for x in complete)} 道："
          + "、".join(f"第 {x['id']} 题" for x in complete if needs_context(x["question"])))

    methods = ("总是改写", "需要时才改写", "原话 + 改写")
    recall = {m: [] for m in methods}
    for x in complete:
        for m in methods:
            recall[m].append(ev.recall_at(ev.ranks_of(top5(conv, base, m, x["question"], cache[x["question"]]), ev.slots(x))))
    found = {m: [all(any(i in top5(conv, base, m, t["question"], t["standalone"]) for i in slot) for slot in ev.slots(t))
                 for t in follow_ups] for m in methods}

    print("\n== 2. 三种做法 ==")
    print(f"不改写时：42 道完整的题 Recall@5 {np.mean([ev.recall_at(ev.ranks_of([i for i, _ in base.retrieve(x['question'])['hits']], ev.slots(x))) for x in complete]):.3f}")
    for m in methods:
        print(f"{m}：42 道完整的题 Recall@5 {np.mean(recall[m]):.3f}；12 个追问，前 5 条里有依据 {sum(found[m])}/12")
    print("\n== 3. 三种做法结果不同的题（完整的题看 Recall@5，追问看有没有依据）==")
    for n, x in enumerate(complete):
        if len({recall[m][n] for m in methods}) > 1:
            print(f"[{x['id']}] {x['question']} → {cache[x['question']]}：" + "；".join(f"{m} {recall[m][n]:.2f}" for m in methods))
    for n, t in enumerate(follow_ups):
        if len({found[m][n] for m in methods}) > 1:
            print(f"[{t['id']}] {t['question']} → {t['standalone']}：" + "；".join(f"{m} {'✓' if found[m][n] else '✗'}" for m in methods))
