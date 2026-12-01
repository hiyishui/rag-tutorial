"""第九章第三节练习 2 参考答案：去掉一步，看它到底有多大作用。

工作流的两个开关：max_searches=1 时检索一次就生成，不让模型判断资料够不够；expand=False 时不顺着引用和废止补条文。
在“多条综合”“新规与时效”“无答案”三类 24 题上，分别去掉其中一步，和完整的工作流比。完整工作流的回答取 29_workflow.py
的缓存，要先运行它；去掉一步的回答缓存在 data/project/cache/work_29_*.json。第一次运行约 6 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_29_ablation.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import agent as ag  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import retrieval as rt  # noqa: E402

TYPES = ("多条综合", "新规与时效", "无答案")

if __name__ == "__main__":
    if not (config.CACHE / "29_workflow.json").exists():
        sys.exit("请先运行 uv run python experiments/29_workflow.py")
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])
    records, items = retriever.records, ev.load_eval_set()
    full = {r["id"]: r for r in ev.cached("29_workflow", items, None)}
    items = [x for x in items if x["type"] in TYPES]
    variants = {"完整": (None, None), "不判断": ("work_29_no_check", ag.Workflow(retriever, max_searches=1)),
                "不补全": ("work_29_no_expand", ag.Workflow(retriever, expand=False))}
    runs = {name: [full[x["id"]] for x in items] if not cache else
            ev.cached(cache, items, lambda x, w=workflow: {"id": x["id"]} | w.run(x["question"]))
            for name, (cache, workflow) in variants.items()}
    scores = {name: [ev.score(x, r, records) for x, r in zip(items, rows)] for name, rows in runs.items()}
    slots = sum(len(x["evidence"]) for x in items)
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    print(f"== {len(items)} 题（{'、'.join(TYPES)}）==")
    print(dp.pad("做法", 8) + "".join(dp.pad(h, w, True) for h, w in (("资料有依据", 12), ("关键点", 8), ("引用依据", 10),
                                                                     ("拒答", 6), ("调用模型", 10), ("每题用时", 10))))
    for name, rows in runs.items():
        s = scores[name]
        found = sum(any(j in r["used"] for j in slot) for x, r in zip(items, rows) for slot in ev.slots(x))
        print(dp.pad(name, 8) + dp.pad(f"{found}/{slots}", 12, True)
              + dp.pad(f"{sum(sum(v['hits']) for v in s)}/{sum(len(x['keypoints']) for x in items)}", 8, True)
              + dp.pad(f"{sum(v['cited_gold'] for v in s)}/{slots}", 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(f"{np.mean([r['calls'] for r in rows]):.1f} 次", 10, True)
              + dp.pad(f"{np.mean([r['seconds'] for r in rows]):.1f} 秒", 10, True))
    print("\n== 关键点命中数或者拒答和完整工作流不同的题 ==")
    for i, x in enumerate(items):
        a, refused = sum(scores["完整"][i]["hits"]), scores["完整"][i]["refused"]
        for name in ("不判断", "不补全"):
            if (b := sum(scores[name][i]["hits"])) != a:
                print(f"[{x['id']}] {x['question']}｜关键点：完整 {a} → {name} {b}/{len(x['keypoints'])}")
            if not x["evidence"] and scores[name][i]["refused"] != refused:
                print(f"[{x['id']}] {x['question']}｜完整{'拒答' if refused else '没拒答'} → {name}{'拒答' if not refused else '没拒答'}")
