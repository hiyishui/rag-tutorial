"""第二章第二节练习 1 参考答案：固定 200 字切分时，重叠取 0、25、50、100 字，结果怎么变。

运行（在项目根目录）：uv run python code/C2/work_05_overlap.py
"""

from importlib import import_module

import numpy as np

compare = import_module("05_compare")
fixed = import_module("05_fixed_size")

items, questions = compare.load_eval()
print(f"{'重叠':>4}{'块数':>6}  {'答案句被切断':<14}{'没有命中':<14}{'命中':>4}{'可引用':>5}{'前3块字数':>8}")
runs = []
for overlap in [0, 25, 50, 100]:
    chunks = compare.make_chunks(lambda text: fixed.fixed_size_split(text, 200, overlap))
    cut, missed, hits, cites, context = compare.evaluate(chunks, items, questions)
    runs.append((overlap, chunks, [q for q in missed if q not in cut]))
    print(f"{overlap:>5}{len(chunks):>7}  {str(cut):<18}{str(missed):<16}{hits:>4}{cites:>6}{context:>10.0f}")

print("\n答案句没被切断、却没有命中的题：含答案句的块排第几，前 3 名是哪几块")
for overlap, chunks, missed in runs:
    if not missed:
        continue
    vectors = compare.why.embed(chunks)
    for q in missed:
        scores = vectors @ questions[q - 1]
        order = [int(i) for i in np.argsort(-scores)]
        gold = [i for i, chunk in enumerate(chunks) if items[q - 1]["answer"] in chunk]
        print(f"  重叠 {overlap}，第 {q} 题：前 3 名是第 {order[:3]} 块（相似度 {[round(float(scores[i]), 3) for i in order[:3]]}）；"
              f"含答案句的第 {gold} 块排第 {[order.index(g) + 1 for g in gold]} 名（相似度 {[round(float(scores[g]), 3) for g in gold]}）")
