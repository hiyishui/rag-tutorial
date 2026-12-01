"""第八章第六节练习 2 参考答案：没命中的关键点，是检索的问题还是生成的问题？

规则同第六章第一节：一题有关键点没命中时，看这题的依据条文是不是都在交给模型的资料里——
有依据不在资料里，记为检索的问题；都在资料里，模型还是没答出来，记为生成的问题。
对主方案、前 10 条、补查引用、整部法律四种做法各统计一遍（整部法律的资料就是整部法规）。
要先运行过 experiments/25_generation.py，只读缓存，不调用模型。
运行（在 code/project/ 目录下）：uv run python exercises/work_25_attribution.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import index_construction as ic  # noqa: E402

RUNS = {"主方案": "25_main", "前 10 条": "25_k10", "补查引用": "25_refs", "整部法律": "25_whole_law"}

if __name__ == "__main__":
    records = {r["id"]: r for r in ic.load_records()}
    items = ev.load_eval_set()
    for name, cache in RUNS.items():
        rows = json.loads((config.CACHE / f"{cache}.json").read_text(encoding="utf-8"))
        blame = {"检索": [], "生成": []}
        for x, r in zip(items, rows):
            missed = sum(not h for h in ev.score(x, r, records)["hits"])
            if missed:
                in_context = all(any(i in r["used"] for i in slot) for slot in ev.slots(x))
                blame["生成" if in_context else "检索"].append(f"{x['id']}" + (f"×{missed}" if missed > 1 else ""))
        print(f"{name}：没命中 {sum(len(v) for v in blame.values())} 题；"
              + "；".join(f"{k}的问题 {len(v)} 题（{'、'.join(v) or '无'}）" for k, v in blame.items()))
