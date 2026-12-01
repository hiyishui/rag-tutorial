"""第九章第二节实验：索引里存什么？几种检索文字和子块检索，在两套题上比一比。

四种索引，检索流程都同第八章第四节（混合检索取 20 条候选，重排取前 5 条），重排用的文字和建索引的文字相同：
  只有原文：去掉第一行的出处；
  出处 + 原文：第八章第三节的主索引；
  出处 + 说明 + 原文：出处和原文之间加一行模型读整部法规后写的说明（index_enhancement.py）；
  子块检索：每一款、每一项一个子块，检索到子块，换成它所在的条，再用整条（出处 + 原文）重排。
两套题同第九章第一节：本项目评测集有依据的 42 题；第六章评测集去掉重复后的 36 题。
模型写的说明存在 data/project/contexts.jsonl，已随仓库提交；删掉它会重新生成，约 40 分钟。
另建的三个索引在 data/project/cache/28_*.db，第一次运行约 4 分钟（不含生成说明）。
运行（在 code/project/ 目录下）：uv run python experiments/28_index.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import index_construction as ic  # noqa: E402
from modules import index_enhancement as ie  # noqa: E402
from modules import retrieval as rt  # noqa: E402

SHOW = ["劳动合同法第二十一条", "劳动合同法第四十条", "劳动合同法第四十六条", "劳动合同法第四十七条"]
NUMBER = re.compile(rf"第([{dp.CN}]+|\d+)条")


class Variant(rt.Retriever):
    """换一个索引检索；重排用 texts 里的文字，和建这个索引用的文字相同。"""

    def __init__(self, client, texts, reranker):
        super().__init__(client)
        self.texts, self.reranker = texts, reranker  # 重排模型和主检索器共用，不重复加载

    def rerank(self, question, ids):
        scores = self.reranker.predict([(question, self.texts[i]) for i in ids]) if ids else []
        return sorted(zip(ids, map(float, scores)), key=lambda x: -x[1])


class Children(rt.Retriever):
    """子块检索：取 60 个子块，换成它们所在的条，去掉重复，留前 20 条；重排同主方案，用整条。"""

    def hybrid(self, question, law=None, n=rt.TOP_N, vector=None):
        hits = super().hybrid(question, law, n=n * 3, vector=vector)
        return [(i, None) for i in list(dict.fromkeys(i.split("#")[0] for i, _ in hits))[:n]]

    def lookup(self, law, numbers):
        return list(dict.fromkeys(i.split("#")[0] for i in super().lookup(law, numbers)))


def plain(question):
    return re.sub(r"[\s，。？！、“”\"]", "", question)


def made_up(record, context):
    """说明里提到、原文里却没有的条号（不算这一条自己）。"""
    own = set(NUMBER.findall(record["text"])) | {record["label"][1:-1]}
    return sorted(set(NUMBER.findall(context)) - own)


if __name__ == "__main__":
    base = rt.Retriever()
    base.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好
    records = list(base.records.values())
    contexts = ie.write_contexts(records)  # 已经有 contexts.jsonl 时直接读取

    print("== 1. 模型写的说明 ==")
    flagged = {r["id"]: made_up(r, contexts[r["id"]]) for r in records}
    print(f"{len(contexts)} 条，平均 {np.mean([len(c) for c in contexts.values()]):.0f} 字；"
          f"提到了原文没有的条号的：{sum(bool(v) for v in flagged.values())} 条")
    for i in SHOW:
        note = f"（原文没有：{'、'.join(f'第{n}条' for n in flagged[i])}）" if flagged[i] else ""
        print(f"[{i}]{note} {contexts[i]}")

    cache = config.CACHE
    cache.mkdir(parents=True, exist_ok=True)
    texts = {"只有原文": {r["id"]: r["text"] for r in records},
             "出处 + 说明 + 原文": {r["id"]: ie.context_text(r, contexts) for r in records}}
    methods = {"只有原文": Variant(ie.build_index(cache / "28_plain.db", [(r["id"], texts["只有原文"][r["id"]], r) for r in records]),
                                  texts["只有原文"], base.reranker),
               "出处 + 原文": base,
               "出处 + 说明 + 原文": Variant(ie.build_index(cache / "28_context.db", [(r["id"], texts["出处 + 说明 + 原文"][r["id"]], r)
                                                                                    for r in records]),
                                            texts["出处 + 说明 + 原文"], base.reranker)}
    child_rows = [(i, text, r) for r in records for i, text in ie.children(r)]
    methods["子块检索"] = Children(ie.build_index(cache / "28_children.db", child_rows))
    methods["子块检索"].reranker = base.reranker
    print(f"\n子块：{len(records)} 条拆成 {len(child_rows)} 个子块")

    project = [x for x in ev.load_eval_set() if x["evidence"]]
    seen = {plain(x["question"]) for x in ev.load_eval_set()}
    chapter6 = [x for x in json.loads((config.ROOT / "data" / "C6" / "eval_set.json").read_text(encoding="utf-8"))
                if x["evidence"] and plain(x["question"]) not in seen]
    for n, (name, items) in enumerate((("本项目的评测集", project), ("第六章的评测集", chapter6)), 2):
        ranks = {m: [ev.ranks_of([i for i, _ in r.retrieve(x["question"], k=None)["hits"]], ev.slots(x)) for x in items]
                 for m, r in methods.items()}
        metrics = {m: {"Recall@20": [ev.recall_at(r, 20) for r in rk], "Hit@5": [ev.hit_at(r) for r in rk],
                       "Recall@5": [ev.recall_at(r) for r in rk], "MRR": [ev.reciprocal_rank(r) for r in rk]}
                   for m, rk in ranks.items()}
        print(f"\n== {n}. {name}（{len(items)} 题）==")
        print(dp.pad("索引", 20) + "".join(dp.pad(k, 11, True) for k in ("Recall@20", "Hit@5", "Recall@5", "MRR")))
        for m in methods:
            print(dp.pad(m, 20) + "".join(dp.pad(f"{np.mean(v):.3f}", 11, True) for v in metrics[m].values()))
        for m in methods:
            if m == "出处 + 原文":
                continue
            parts = []
            for k in ("Recall@5", "MRR"):
                diff, low, high = ev.paired_bootstrap(metrics["出处 + 原文"][k], metrics[m][k])
                parts.append(f"{k} {diff:+.3f} [{low:+.3f}, {high:+.3f}]")
            better = sum(a > b for a, b in zip(metrics[m]["MRR"], metrics["出处 + 原文"]["MRR"]))
            worse = sum(a < b for a, b in zip(metrics[m]["MRR"], metrics["出处 + 原文"]["MRR"]))
            print(f"  出处 + 原文 → {dp.pad(m, 18)}{'；'.join(parts)}；MRR 变好 {better} 题，变差 {worse} 题")
        print("  依据的名次变了的题（出处 + 原文 → 出处 + 说明 + 原文；- 表示前 20 名里没有）：")
        fmt = lambda rk: "/".join(str(r) if r and r <= 20 else "-" for r in rk)  # noqa: E731
        for x, a, b in zip(items, ranks["出处 + 原文"], ranks["出处 + 说明 + 原文"]):
            if a != b:
                print(f"    [{x['id']}] {x['question']}：{fmt(a)} → {fmt(b)}")
