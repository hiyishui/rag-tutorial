"""第八章第六节实验：生成的几种做法和两条基线，在评测集上用规则打分。

七种做法：
  主方案：融合 + 重排取前 5 条，第五节的提示词（同 main.py evaluate）；
  只用向量：向量检索取前 5 条，不用 BM25 和重排；
  前 10 条：融合 + 重排取前 10 条；
  补查引用：前 5 条再接上它们引用的条文（第四节练习 3）；
  第五章的说法：提示词规则 2 换回第五章的原话（第五节 3.4）；
  闭卷：不检索，只把问题交给模型（同 main.py closed-book）；
  整部法律：把依据条文所在的整部法规放进资料，无答案题用主方案检索第 1 条所在的法规；上下文窗口调到 16384。
回答缓存在 data/project/cache/25_*.json，再次运行时直接读取；第一次运行约 30 分钟，其中整部法律约 12 分钟。
整部法律要用本机 Ollama 自己的 /api/chat 接口在请求里调大窗口，OpenAI 兼容接口做不到（第一章第二节）。
运行（在 code/project/ 目录下）：uv run python experiments/25_generation.py
"""

import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exercises")]  # 让脚本能导入 code/project/ 下的模块和第四节练习 3 的 references
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import llm  # noqa: E402
from modules import retrieval as rt  # noqa: E402

import work_23_expand_refs as refs  # noqa: E402

CH5_SYSTEM = import_module("24_rule_wording").CH5_SYSTEM  # 规则 2 换回第五章原话的提示词
NUM_CTX = 16384  # 第一章第二节建议的窗口；最长的一题（劳动合同法加实施条例）约 9500 个 token


class VectorOnly:
    """只用向量检索的检索器：条号直达照旧，其余问题取向量检索的结果，不用 BM25 和重排。"""

    def __init__(self, base):
        self.base, self.records = base, base.records

    def retrieve(self, question, k=5):
        laws, numbers = rt.parse(question)
        if len(laws) == 1 and numbers:
            return self.base.retrieve(question, k)
        hits = self.base.search(question, "dense", n=50)
        return {"route": "只用向量", "laws": laws, "hits": hits[:k] if k else hits}


def closed_book(item):
    """闭卷：不给资料，只把问题交给模型。"""
    start = time.perf_counter()
    resp = llm.client.chat.completions.create(model=config.MODEL_NAME, messages=[{"role": "user", "content": item["question"]}],
                                              temperature=0, seed=config.SEED, max_tokens=gen.MAX_TOKENS, **llm.EXTRA)
    return {"id": item["id"], "order": [], "used": [], "context": "", "answer": resp.choices[0].message.content.strip(),
            "prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens,
            "seconds": time.perf_counter() - start}


def whole_law(item, laws, by_law):
    """整部法律：每部法规先写一行出处，各条依次编号，用 Ollama 自己的接口在请求里把窗口调到 NUM_CTX。"""
    parts, used = [], []
    for law in laws:
        first = by_law[law][0]
        parts.append(f"《{first['law']}》（{first['level']}）全文：")
        for r in by_law[law]:
            used.append(r["id"])
            parts.append(f"[{len(used)}] {r['text']}")
    context = "\n\n".join(parts)
    start = time.perf_counter()
    result = ev.ollama_chat(gen.messages(item["question"], context), num_ctx=NUM_CTX)
    return {"id": item["id"], "order": [], "used": used, "context_chars": len(context), "answer": result["message"]["content"].strip(),
            "prompt_tokens": result["prompt_eval_count"], "completion_tokens": result["eval_count"],
            "seconds": time.perf_counter() - start}


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    records = retriever.records
    items = ev.load_eval_set()
    by_law = {}
    for r in records.values():
        by_law.setdefault(r["short"], []).append(r)
    main = ev.cached("25_main", items, lambda x: ev.answer_item(retriever, x))
    laws = {x["id"]: list(dict.fromkeys(records[slot[0]]["short"] for slot in ev.slots(x)))
            or [records[r["order"][0]]["short"]] for x, r in zip(items, main)}
    runs = {"主方案": main,
            "只用向量": ev.cached("25_vector", items, lambda x: ev.answer_item(VectorOnly(retriever), x)),
            "前 10 条": ev.cached("25_k10", items, lambda x: ev.answer_item(retriever, x, k=10)),
            "补查引用": ev.cached("25_refs", items, lambda x: ev.answer_item(
                retriever, x, expand=lambda ids: [j for i in ids for j in refs.references(records[i], records)])),
            "第五章的说法": ev.cached("25_ch5_rule2", items, lambda x: ev.answer_item(retriever, x, system=CH5_SYSTEM)),
            "闭卷": ev.cached("25_closed", items, closed_book),
            "整部法律": ev.cached("25_whole_law", items, lambda x: whole_law(x, laws[x["id"]], by_law))}
    scores = {name: [ev.score(x, r, records) for x, r in zip(items, rows)] for name, rows in runs.items()}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    points = sum(len(items[i]["keypoints"]) for i in answerable)
    slots = sum(len(items[i]["evidence"]) for i in answerable)

    print(f"== 1. 七种做法的规则得分（关键点、引用依据、误拒算有依据的 {len(answerable)} 题，拒答算无答案的 {len(unanswerable)} 题）==")
    print(dp.pad("做法", 14) + "".join(dp.pad(h, w, True) for h, w in (("关键点", 8), ("引用依据", 10), ("拒答", 6), ("误拒", 6),
                                                                      ("越界", 6), ("截断", 6), ("资料", 9),
                                                                      ("每题用时", 10))))
    for name, rows in runs.items():
        s = scores[name]
        chars = np.mean([r.get("context_chars", len(r.get("context", ""))) for r in rows])
        cited = f"{sum(s[i]['cited_gold'] for i in answerable)}/{slots}" if name != "闭卷" else "-"
        print(dp.pad(name, 14) + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{points}", 8, True) + dp.pad(cited, 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True) + dp.pad(str(sum(x["invalid"] for x in s)), 6, True)
              + dp.pad(str(sum(r["completion_tokens"] >= gen.MAX_TOKENS for r in rows)), 6, True)
              + dp.pad(f"{chars:.0f} 字", 9, True) + dp.pad(f"{np.mean([r['seconds'] for r in rows]):.1f} 秒", 10, True))

    print("\n== 2. 按题型看关键点命中 ==")
    print(dp.pad("题型", 12) + "".join(dp.pad(name, 14, True) for name in runs))
    for t, idx in ev.by_type([items[i] for i in answerable], answerable).items():
        total = sum(len(items[i]["keypoints"]) for i in idx)
        print(dp.pad(t, 12) + "".join(dp.pad(f"{sum(sum(scores[n][i]['hits']) for i in idx)}/{total}", 14, True) for n in runs))

    print(f"\n== 3. 和主方案比：每题关键点命中率之差（有依据的 {len(answerable)} 题），配对 bootstrap 的 95% 置信区间 ==")
    rate = {n: [np.mean(scores[n][i]["hits"]) for i in answerable] for n in runs}
    for name in list(runs)[1:]:
        diff, low, high = ev.paired_bootstrap(rate["主方案"], rate[name])
        print(f"{dp.pad(name, 14)}{diff:+.3f}  [{low:+.3f}, {high:+.3f}]")
