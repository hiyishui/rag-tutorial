"""第九章第一节实验：第四章第三节让模型变换问题的几种做法，搬到项目的评测集上比一比。

六种做法，重排都用原问题，另有说明的除外：
  原问题：第八章第四节的主方案，不变换；
  只用改写：只用改写后的问题取候选，同第四章第三节；
  原问题 + 改写：两个问题各取 20 条候选，合并（query.py 的 rewrite）；
  重排用改写：候选同上，重排改用改写后的问题；
  HyDE：假想条文和原问题的向量取平均（query.py 的 hyde）；
  分解：拆成小问题，各自检索、用小问题重排，轮流取（query.py 的 decompose）。
只算有依据条文的 42 题；问题里有条号的不变换。Recall@20 看前 20 名有没有找到（除了分解，前 20 名就是重排前的候选），其余同第八章第六节。
模型的变换结果缓存在 data/project/cache/27_transforms.json，再次运行时直接读取，只重做检索。第一次运行约 5 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/27_transforms.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import query as qu  # noqa: E402
from modules import retrieval as rt  # noqa: E402

CACHE = config.CACHE / "27_transforms.json"
SHOW = [17, 20, 23, 28, 36]  # 第 2 部分展示变换结果的题：口语题、典型请求和几道没找全依据的题


class RewriteOnly(qu.QueryRetriever):
    """只用改写后的问题取候选，不要原问题这一路（第四章第三节的做法）。"""

    def candidates(self, question):
        return [i for i, _ in self.base.hybrid(self.transform(question))]


class RerankRewritten(qu.QueryRetriever):
    """候选同“原问题 + 改写”，重排改用改写后的问题。"""

    def retrieve(self, question, k=5):
        if rt.parse(question)[1]:
            return self.base.retrieve(question, k)
        hits = self.base.rerank(self.transform(question), self.candidates(question))
        return {"route": "改写 + 重排", "laws": [], "hits": hits[:k] if k else hits}


def recall_20(ranks):
    return ev.recall_at(ranks, 20)


if __name__ == "__main__":
    base = rt.Retriever()
    base.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for mode in qu.PROMPTS:
        cache.setdefault(mode, {})
    methods = {"原问题": base, "只用改写": RewriteOnly(base, "rewrite", cache["rewrite"]),
               "原问题 + 改写": qu.QueryRetriever(base, "rewrite", cache["rewrite"]),
               "重排用改写": RerankRewritten(base, "rewrite", cache["rewrite"]),
               "HyDE": qu.QueryRetriever(base, "hyde", cache["hyde"]),
               "分解": qu.QueryRetriever(base, "decompose", cache["decompose"])}
    items = [x for x in ev.load_eval_set() if x["evidence"]]
    ranks, seconds = {m: [] for m in methods}, {m: [] for m in methods}
    for x in items:
        for m, retriever in methods.items():
            start = time.perf_counter()
            order = [i for i, _ in retriever.retrieve(x["question"], k=None)["hits"]]
            seconds[m].append(time.perf_counter() - start)
            ranks[m].append(ev.ranks_of(order, ev.slots(x)))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = {m: {"Recall@20": [recall_20(r) for r in ranks[m]], "Hit@5": [ev.hit_at(r) for r in ranks[m]],
                   "Recall@5": [ev.recall_at(r) for r in ranks[m]], "MRR": [ev.reciprocal_rank(r) for r in ranks[m]]}
               for m in methods}
    model_seconds = {m: np.mean([v["seconds"] for v in r.transforms.values()]) if m != "原问题" else 0.0
                     for m, r in methods.items()}

    print(f"== 1. 六种做法（有依据的 {len(items)} 题；模型用时是变换一次的平均，检索用时是本次运行的平均）==")
    print(dp.pad("做法", 14) + "".join(dp.pad(k, 11, True) for k in ("Recall@20", "Hit@5", "Recall@5", "MRR"))
          + dp.pad("模型用时", 10, True) + dp.pad("检索用时", 10, True))
    for m in methods:
        print(dp.pad(m, 14) + "".join(dp.pad(f"{np.mean(v):.3f}", 11, True) for v in metrics[m].values())
              + dp.pad(f"{model_seconds[m]:.2f} 秒", 10, True) + dp.pad(f"{np.mean(seconds[m]):.2f} 秒", 10, True))

    print("\n== 2. 变换的样子（依据排第几；- 表示前 20 名里没有）==")
    by_id = {x["id"]: n for n, x in enumerate(items)}
    for qid in SHOW:
        x = items[by_id[qid]]
        print(f"[{qid}] {x['question']}（依据：{'、'.join(e.split('|')[0] for e in x['evidence'])}）")
        for m in methods:
            shown = "/".join(str(r) if r and r <= 20 else "-" for r in ranks[m][by_id[qid]])
            text = methods[m].transforms.get(x["question"], {}).get("text", "").replace("\n", " ｜ ") if m != "原问题" else ""
            print(f"    {dp.pad(m, 14)}{dp.pad(shown, 10)}{text if m in ('原问题 + 改写', 'HyDE', '分解') else ''}")

    print("\n== 3. 按题型看 Recall@5 ==")
    print(dp.pad("题型", 12) + dp.pad("题数", 6, True) + "".join(dp.pad(m, 14, True) for m in methods))
    for t, idx in ev.by_type(items, range(len(items))).items():
        print(dp.pad(t, 12) + dp.pad(str(len(idx)), 6, True)
              + "".join(dp.pad(f"{np.mean([metrics[m]['Recall@5'][i] for i in idx]):.3f}", 14, True) for m in methods))

    print("\n== 4. 和原问题比：配对 bootstrap，后者减前者，95% 置信区间 ==")
    for m in list(methods)[1:]:
        print(f"原问题 → {m}")
        for k in ("Recall@20", "Recall@5", "MRR"):
            diff, low, high = ev.paired_bootstrap(metrics["原问题"][k], metrics[m][k])
            better = sum(a > b for a, b in zip(metrics[m][k], metrics["原问题"][k]))
            worse = sum(a < b for a, b in zip(metrics[m][k], metrics["原问题"][k]))
            print(f"  {dp.pad(k, 10)}{diff:+.3f}  [{low:+.3f}, {high:+.3f}]  变好 {better} 题，变差 {worse} 题")
