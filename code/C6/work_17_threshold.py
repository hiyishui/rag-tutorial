"""第六章第二节练习 1 参考答案：忠实度要多少分才算“有依据”？换几个阈值，看和作者标注的一致率。

用 17_ragas_vs_labels.py 算过的忠实度（有缓存时几秒钟就完）。
运行（在项目根目录）：uv run python code/C6/work_17_threshold.py
"""

import asyncio
import math
from importlib import import_module

import numpy as np
from ragas.metrics.collections import Faithfulness

vl = import_module("17_ragas_vs_labels")
setup = vl.setup


async def main():
    rows = [(q, a) for q in setup.load_labels() for a in q["answers"]]
    scores = await vl.score_all(Faithfulness(llm=setup.evaluator()), rows)
    clear = [(a["label"], x) for (_, a), x in zip(rows, scores) if a["label"] != "拿不准"]
    for label in ["有依据", "无依据"]:
        s = [x for a, x in clear if a == label and not math.isnan(x)]
        print(f"作者标为{label}的 {sum(a == label for a, _ in clear)} 个回答：RAGAS 平均 {np.mean(s):.2f} 分，"
              f"得 1 分的 {sum(x == 1 for x in s)} 个")

    print("\n阈值（不低于它算有依据）   一致率        找出无依据    误判有依据")
    for threshold in [1.0, 0.8, 0.6, 0.5]:
        pairs = [(a, vl.verdict(x, threshold)) for a, x in clear]
        agree = sum(a == v for a, v in pairs)
        found = sum(a == v == "无依据" for a, v in pairs)
        wrong = sum(a == "有依据" and v == "无依据" for a, v in pairs)
        print(f"{threshold:>10.1f}{agree:>18}/{len(pairs)} = {agree / len(pairs):.1%}"
              f"{found:>10}/{sum(a == '无依据' for a, _ in pairs)}{wrong:>10}/{sum(a == '有依据' for a, _ in pairs)}")


if __name__ == "__main__":
    asyncio.run(main())
