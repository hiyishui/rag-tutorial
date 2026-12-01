"""第八章第六节练习 1 参考答案：取几条才够？看 Recall@k 随 k 怎么变。

主方案（融合 + 重排）对每题排出了 20 条候选的完整顺序，缓存在 data/project/cache/25_main.json 的 order 里；
条号直达的题只有取出的那几条。这里不再检索，直接用缓存的顺序算 k = 1、3、5、10、20 时的 Recall@k，按题型列出。
要先运行过 experiments/25_generation.py。
运行（在 code/project/ 目录下）：uv run python exercises/work_25_recall_at_k.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402

KS = [1, 3, 5, 10, 20]

if __name__ == "__main__":
    items = ev.load_eval_set()
    rows = json.loads((config.CACHE / "25_main.json").read_text(encoding="utf-8"))
    pairs = [(x, ev.ranks_of(r["order"], ev.slots(x))) for x, r in zip(items, rows) if x["evidence"]]
    print(dp.pad("题型", 12) + dp.pad("题数", 6, True) + "".join(dp.pad(f"Recall@{k}", 11, True) for k in KS))
    for t, group in (ev.by_type([x for x, _ in pairs], pairs) | {"合计": pairs}).items():
        print(dp.pad(t, 12) + dp.pad(str(len(group)), 6, True)
              + "".join(dp.pad(f"{np.mean([ev.recall_at(rk, k) for _, rk in group]):.3f}", 11, True) for k in KS))
    print("\n前 20 名里也没有的依据：")
    for x, rk in pairs:
        for slot, r in zip(x["evidence"], rk):
            if r is None:
                print(f"  第 {x['id']} 题 {x['question']}：{slot}")
