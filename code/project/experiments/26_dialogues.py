"""第八章第七节实验：多轮对话里的追问，几种做法在 6 段对话上比一比。

data/project/dialogues.json 有 6 段对话、12 个追问，每个追问标了依据条文和关键点，写法同第六节的评测集。
四种做法：
  只用最新问题：追问原样拿去检索；
  改写：先把追问改写成完整的问题再检索；
  改写 + 沿用：再接上上一轮回答引用过的条文（Conversation 的默认做法）；
  存原话：同“改写 + 沿用”，但历史里存用户的原话，而不是改写后的问题（第五章第二节的做法）。
几种做法生成时都带着最近 1 轮历史。第一轮没有历史，几种做法一样，只统计追问。
回答缓存在 data/project/cache/26_dialogues.json，再次运行时直接读取；第一次运行约 5 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/26_dialogues.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import conversation as cv  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402


class RawHistory(cv.Conversation):
    """历史里存用户的原话，而不是改写后的问题。"""

    def _finish(self, question, *args):
        turn = super()._finish(question, *args)
        self.history[-1] = (question, self.history[-1][1])
        return turn


SETTINGS = {"只用最新问题": (cv.Conversation, {"rewrite": False, "carry": False}),
            "改写": (cv.Conversation, {"carry": False}), "改写 + 沿用": (cv.Conversation, {}), "存原话": (RawHistory, {})}


def follow_ups(dialogues):
    """把追问摊平成评测集的样子，编号“对话-轮次”，好用第六节的 check_eval_set 检查标注。"""
    return [{"id": f"{d['id']}-{n + 1}", "type": "追问", **t} for d in dialogues for n, t in enumerate(d["turns"]) if n]


def run(retriever, dialogues, cls, options):
    """用一种做法把每段对话从头问到尾，记下每一轮。"""
    conv, rows = cls(retriever, **options), []
    for d in dialogues:
        conv.reset()
        for n, t in enumerate(d["turns"]):
            start = time.perf_counter()
            turn = conv.ask(t["question"])
            rows.append({"id": f"{d['id']}-{n + 1}", "standalone": turn.standalone, "route": turn.route,
                         "used": [r["id"] for r in turn.used], "answer": turn.answer,
                         "seconds": time.perf_counter() - start})
    return rows


def score(item, row, records):
    """资料里有没有依据条文（每个槽都有才算），关键点命中了哪些（在换成法规名的回答上检查，同第六节）。"""
    return {"found": all(any(i in row["used"] for i in slot) for slot in ev.slots(item)),
            "hits": ev.keypoint_hits(gen.render(row["answer"], [records[i] for i in row["used"]]), item["keypoints"])}


if __name__ == "__main__":
    dialogues = json.loads(config.DIALOGUES.read_text(encoding="utf-8"))
    items = follow_ups(dialogues)
    retriever = rt.Retriever()
    print("== 1. 检查标注 ==")
    problems = ev.check_eval_set(items, retriever.records)
    print(f"{len(dialogues)} 段对话，{len(items)} 个追问；" + ("\n".join(problems) if problems else "标注检查通过"))

    path = config.CACHE / "26_dialogues.json"
    if path.exists():
        runs = json.loads(path.read_text(encoding="utf-8"))
    else:
        runs = {name: run(retriever, dialogues, *setting) for name, setting in SETTINGS.items()}
        config.CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = {name: {r["id"]: r for r in rs} for name, rs in runs.items()}
    scores = {name: {x["id"]: score(x, rows[name][x["id"]], retriever.records) for x in items} for name in SETTINGS}

    print("\n== 2. 逐个追问：资料里有没有依据条文（✓/✗），关键点命中几个 ==")
    for x in items:
        main, raw = rows["改写 + 沿用"][x["id"]], rows["存原话"][x["id"]]
        print(f"[{x['id']}] {x['question']} → {main['standalone']}（{main['route']}）")
        if raw["standalone"] != main["standalone"]:
            print(f"    存原话时改写成：{raw['standalone']}")
        print("    " + "；".join(f"{name} {'✓' if s['found'] else '✗'} {sum(s['hits'])}/{len(s['hits'])}"
                                  for name, s in ((name, scores[name][x["id"]]) for name in SETTINGS)))

    print(f"\n== 3. 汇总（{len(items)} 个追问）==")
    for name in SETTINGS:
        s = scores[name].values()
        seconds = [rows[name][x["id"]]["seconds"] for x in items]
        print(f"{name}：资料里有依据 {sum(v['found'] for v in s)}/{len(items)}，"
              f"关键点 {sum(sum(v['hits']) for v in s)}/{sum(len(v['hits']) for v in s)}，追问平均 {sum(seconds) / len(seconds):.1f} 秒")
