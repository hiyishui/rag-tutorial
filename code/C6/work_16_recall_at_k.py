"""第六章第一节练习 1 参考答案：交给模型的资料从 3 条改成 1、5、10 条，Hit@k 和 Recall@k 怎么变？

用 16_retrieval_eval.py 的“加上下文”做法（第五章的检索链路），只跑一遍检索，再用不同的 k 计算指标。
运行（在项目根目录）：uv run python code/C6/work_16_recall_at_k.py
"""

from importlib import import_module

import numpy as np

rv = import_module("16_retrieval_eval")
metrics, names_of, cc = rv.metrics, rv.cc.lexical.names_of, rv.cc

if __name__ == "__main__":
    items, golds = rv.load_answerable()
    orders, _ = rv.run([x["question"] for x in items], golds, labels=("加上下文",))["加上下文"]
    ranks = [metrics.ranks_of(order, gold) for order, gold in zip(orders, golds)]
    multi = [r for x, r in zip(items, ranks) if x["type"] == "多条综合"]

    print(f"== 加上下文：k 取不同值（{len(items)} 题；Hit@k 是题数，Recall@k 是平均值）==")
    print("   k   Hit@k   Recall@k   多条综合 6 题的 Recall@k")
    for k in [1, 3, 5, 10]:
        print(f"{k:>4}{sum(metrics.hit_at(r, k) for r in ranks):>8.0f}"
              f"{np.mean([metrics.recall_at(r, k) for r in ranks]):>11.3f}{np.mean([metrics.recall_at(r, k) for r in multi]):>16.3f}")

    print("\n== 多条综合题：两条正确条文各排第几 ==")
    names = names_of(cc.dist.load_corpus()[0])
    for x, r in zip(items, ranks):
        if x["type"] == "多条综合":
            print(f"第 {x['id']} 题 {x['question']}：{'、'.join(f'{e} 第 {n} 名' for e, n in zip(x['evidence'], r))}")
