"""第八章第六节练习 3 参考答案：用 RAGAS 的忠实度给主方案的回答打分，和作者标注、手写评判比一比。

做法同第六章第二节的 17_ragas_vs_labels.py：得分为 1 记为有依据，否则记为无依据；拆不出说法（NaN）的也算有依据。
评判模型的配置也同第六章第二节，只把输出上限从 RAGAS 默认的 1024 个 token 调到 2048：项目的回答长，拆出的说法多，
1024 个 token 写不完逐条的判断，RAGAS 会报 IncompleteOutputException。
RAGAS 只装在教程根目录的环境里（第六章第二节），项目环境没有装，所以这道题在仓库根目录运行。
要先运行过 code/project/ 下的 experiments/25_generation.py 和 25_faithfulness.py（读它们缓存的回答和评判结果）。
第一次运行约 10 分钟，评判模型的回答缓存在 data/C6/cache/ragas_llm/。
运行（在仓库根目录）：uv run python code/project/exercises/work_25_ragas.py
"""

import asyncio
import json
import math
import os
import sys
import time
from collections import Counter
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "C6"))  # 复用第六章第二节的评判模型配置
setup = import_module("17_ragas_setup")
from openai import AsyncOpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import Faithfulness  # noqa: E402

DATA = ROOT / "data" / "project"
LIMIT = asyncio.Semaphore(4)


def evaluator():
    """同第六章第二节的 setup.evaluator()，只是 max_tokens 从默认的 1024 调到 2048。"""
    client = AsyncOpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
    return llm_factory(setup.qt.MODEL, client=client, cache=DiskCacheBackend(str(setup.CACHE_DIR)), temperature=0, seed=42,
                       max_tokens=2048, **setup.qt.EXTRA)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


async def score_all(metric, items, rows):
    """给每个回答算 RAGAS 忠实度，返回得分列表。"""
    async def one(item, row):
        async with LIMIT:
            result = await metric.ascore(user_input=item["question"], response=row["answer"],
                                         retrieved_contexts=setup.split_context(row["context"]))
            return result.value
    return await asyncio.gather(*(one(x, r) for x, r in zip(items, rows)))


def agreement(name, pairs):
    """作者标注 × 某种评判，打印一致率（不含拿不准的回答）。"""
    clear = [(a, v) for a, v in pairs if a != "拿不准"]
    count = Counter(clear)
    agree = count["有依据", "有依据"] + count["无依据", "无依据"]
    print(f"{name}：一致率 {agree}/{len(clear)} = {agree / len(clear):.1%}；作者标为无依据的 "
          f"{count['无依据', '有依据'] + count['无依据', '无依据']} 个，找出 {count['无依据', '无依据']} 个；"
          f"作者标为有依据的 {count['有依据', '有依据'] + count['有依据', '无依据']} 个，误判 {count['有依据', '无依据']} 个")


async def main():
    items = load(DATA / "eval_set.json")
    rows = load(DATA / "cache" / "25_main.json")
    labels = {x["id"]: x["label"] for x in load(DATA / "faithfulness_labels.json")}
    judged = load(DATA / "cache" / "25_judge_main.json")
    start = time.perf_counter()
    scores = await score_all(Faithfulness(llm=evaluator()), items, rows)
    ragas = ["有依据" if math.isnan(s) or s >= 1 else "无依据" for s in scores]
    print(f"== 1. RAGAS 忠实度（主方案的 {len(rows)} 个回答，用时 {time.perf_counter() - start:.0f} 秒）==")
    print(f"得 1 分 {sum(s == 1 for s in scores)} 个，0 到 1 之间 {sum(0 < s < 1 for s in scores)} 个，"
          f"0 分 {sum(s == 0 for s in scores)} 个，拆不出说法（NaN）{sum(math.isnan(s) for s in scores)} 个")
    print("\n== 2. 和作者标注对照 ==")
    agreement("RAGAS", [(labels[x["id"]], v) for x, v in zip(items, ragas)])
    agreement("手写评判", [(labels[x["id"]], j["verdict"]) for x, j in zip(items, judged)])
    print("\n== 3. RAGAS 和作者不一致的回答：被判为推不出的说法 ==")
    metric = Faithfulness(llm=evaluator())
    for x, row, s, v in zip(items, rows, scores, ragas):
        if labels[x["id"]] != "拿不准" and labels[x["id"]] != v:
            _, verdicts = await setup.steps(metric, x["question"], row["answer"], setup.split_context(row["context"]))
            print(f"第 {x['id']} 题（{s:.2f}）{x['question']}：作者 {labels[x['id']]}，RAGAS {v}\n  "
                  + "；".join(d.statement for d in verdicts if d.verdict == 0))


if __name__ == "__main__":
    asyncio.run(main())
