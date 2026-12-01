"""第八章第四节实验：问题里点了法规名，检索时该怎么用它？

三种做法，都是混合检索（RRF 融合）取候选、再重排，只是候选不同：
  全库：不管法规名，全库混合检索的前 20 条；
  硬过滤：只点了一部法规时，只在这部法规里检索前 20 条；
  合并候选：全库的前 20 条，加上每部点名的法规里的前 20 条，去重后一起重排。
两组问题：
  点名：第八章第三节的 35 个问题（“××什么时候开始施行？”“××是为了什么制定的？”），答案就在点名的法规里；
  口语：说的是“劳动法”，答案却在别的法规里——口语里的“劳动法”常常泛指劳动方面的法律。
要先运行过 main.py build-index。第一次重排要加载模型，约半分钟。
运行（在 code/project/ 目录下）：uv run python experiments/23_law_filter.py
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import retrieval as rt  # noqa: E402

COLLOQUIAL = [  # （问题，标准答案）：标准答案都不在《劳动法》里，《劳动法》里最多只有一句原则性规定
    ("劳动法规定经济补偿怎么算？", "劳动合同法第四十七条"),
    ("按劳动法，公司不签书面劳动合同要赔多少？", "劳动合同法第八十二条"),
    ("劳动法对竞业限制的期限有什么规定？", "劳动合同法第二十四条"),
    ("根据劳动法，年休假有几天？", "年休假条例第三条"),
    ("劳动法规定工伤认定要在多长时间内申请？", "工伤保险条例第十七条"),
]


def named_questions(records):
    """第八章第三节 experiments/22_context.py 里的 35 个点名法规的问题。"""
    spec = importlib.util.spec_from_file_location("context", Path(__file__).with_name("22_context.py"))
    context = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(context)
    return [(q, gold) for _, q, gold in context.questions(records)]


def candidates(retriever, question, strategy):
    laws, _ = rt.parse(question)
    if strategy == "全库" or not laws:
        return [i for i, _ in retriever.hybrid(question)]
    if strategy == "硬过滤":
        return [i for i, _ in retriever.hybrid(question, laws[0] if len(laws) == 1 else None)]
    vector = rt.ic.embed([question])[0]  # 合并候选：全库的前 20 条，加上每部点名的法规里的前 20 条
    ids = [i for i, _ in retriever.hybrid(question, vector=vector)]
    for law in laws:
        ids += [i for i, _ in retriever.hybrid(question, law, vector=vector) if i not in ids]
    return ids


if __name__ == "__main__":
    retriever = rt.Retriever()
    groups = {"点名": named_questions(list(retriever.records.values())), "口语": COLLOQUIAL}
    print("每组两个数：标准答案在候选里的题数 / 重排后排第一的题数")
    print(dp.pad("做法", 10) + "".join(dp.pad(f"{name}（{len(qs)} 题）", 16, True) for name, qs in groups.items())
          + dp.pad("候选数", 10, True))
    for strategy in ("全库", "硬过滤", "合并候选"):
        cells, sizes = [], []
        for name, qs in groups.items():
            found = first = 0
            for question, gold in qs:
                ids = candidates(retriever, question, strategy)
                sizes.append(len(ids))
                found += gold in ids
                first += retriever.rerank(question, ids)[0][0] == gold
            cells.append(f"{found} / {first}")
        print(dp.pad(strategy, 10) + "".join(dp.pad(c, 16, True) for c in cells)
              + dp.pad(f"{sum(sizes) / len(sizes):.1f}", 10, True))

    print("\n全库时，重排后没排第一的题：")
    for question, gold in groups["点名"] + groups["口语"]:
        ranked = [i for i, _ in retriever.rerank(question, candidates(retriever, question, "全库"))]
        if ranked[0] != gold:
            print(f"  {question}  应为 {gold}（排第 {ranked.index(gold) + 1}），第一名是 {ranked[0]}")

    print("\n硬过滤时，口语问题重排后的第一名：")
    for question, gold in COLLOQUIAL:
        top = retriever.rerank(question, candidates(retriever, question, "硬过滤"))[0][0]
        print(f"  {question}  应为 {gold}，第一名是 {top}")
