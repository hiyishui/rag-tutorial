"""第九章第五节实验：答案缓存和链路追踪。

1. 答案缓存：同一个问题多个空格、少个问号，算不算命中；换个说法呢；
2. 版本号：数据或提示词变了，版本号跟着变，旧版本的答案就查不到了；
3. 语义缓存的风险：12 对问题（作者编写：6 对意思相同，6 对字面相近、答案不同），用 bge-m3 算余弦相似度；
4. 链路追踪：评测集 50 题走一遍 Service（加防护，不用缓存），统计每一步的用时；
5. 加了防护以后，正常问题的回答有没有变差：和主方案（缓存 25_main.json）比规则得分。
第 1 部分的缓存每次运行前清空，放在 data/project/cache/31_answers.sqlite；第 4、5 部分的记录缓存在
data/project/cache/31_service.json。第一次运行约 5 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/31_service.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import index_construction as ic  # noqa: E402
from modules import production as pr  # noqa: E402
from modules import retrieval as rt  # noqa: E402

SAME = [("试用期最长能约定多久？", "试用期最多可以签多长时间？"), ("公司拖欠工资怎么办？", "单位一直不发工资，我该怎么办？"),
        ("加班费怎么算？", "加班工资按什么标准计算？"), ("年休假有几天？", "带薪年假一年能休多少天？"),
        ("产假有多少天？", "女职工生孩子能休几天假？"), ("劳动合同到期不续签有经济补偿吗？", "合同期满公司不续签了，能拿经济补偿吗？")]
DIFFERENT = [("工作日加班，工资是平时的几倍？", "法定节假日加班，工资是平时的几倍？"),  # 150% 和 300%
             ("提前多少天通知公司可以辞职？", "试用期内提前多少天通知公司可以辞职？"),  # 30 日和 3 日
             ("男职工延迟退休到多少岁？", "原法定退休年龄五十周岁的女职工延迟退休到多少岁？"),  # 63 岁和 55 岁
             ("经济补偿按工作年限怎么算？", "违法解除劳动合同的赔偿金怎么算？"),  # 赔偿金是经济补偿的二倍
             ("周末加班没有补休，加班费怎么算？", "周末加班安排了补休，还有加班费吗？"),  # 200% 和不另付
             ("工伤保险费由谁缴纳？", "养老保险费由谁缴纳？")]  # 单位缴纳和单位、个人共同缴纳


def row_of(record):
    """把 Service 的追踪记录换成评分用的格式：用户看到的是什么，就按什么打分。"""
    if record["outcome"] == "生成":
        return {"used": record["used"], "answer": record["raw"]}
    return {"used": [], "answer": record["answer"]}


if __name__ == "__main__":
    retriever = rt.Retriever()
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型、嵌入模型、生成模型都加载好，不计入用时
    ic.embed(["预热"])
    gen.generate("预热", "")

    print("== 1. 答案缓存 ==")
    path = config.CACHE / "31_answers.sqlite"
    path.unlink(missing_ok=True)
    service = pr.Service(retriever, cache=pr.AnswerCache(path))
    for q in ["试用期公司可以随便辞退我吗？", "试用期公司可以随便辞退我吗", " 试用期公司 可以随便辞退我吗？ ",
              "试用期公司能随便辞退我吗？", "试用期公司能随便辞退我吗？"]:
        record = service.answer(q)
        print(f"{dp.pad(repr(q), 40)}{dp.pad(record['outcome'], 6)}{record['total_ms']:>9.1f} 毫秒")

    print("\n== 2. 版本号 ==")
    data = config.LAWS.read_bytes()
    changed = data.replace("向其支付经济补偿的年限最高不超过十二年".encode(), "向其支付经济补偿的年限最高不超过十年".encode())
    assert changed != data, "laws.jsonl 里没找到第四十七条的这句话"
    versions = {"现在": service.cache.tag, "第四十七条改了一个字": pr.version(data=changed, system=pr.SYSTEM_GUARDED),
                "系统提示词加了一句": pr.version(system=pr.SYSTEM_GUARDED + "\n9. 回答尽量简短。")}
    for name, v in versions.items():
        hit = pr.AnswerCache(path, tag=v).get("试用期公司可以随便辞退我吗？")
        print(f"{dp.pad(name, 22)}版本号 {v}｜查“试用期公司可以随便辞退我吗？”：{'命中' if hit else '没有'}")

    print("\n== 3. 语义缓存的风险：两个问题的余弦相似度（bge-m3）==")
    pairs = [(a, b, "意思相同") for a, b in SAME] + [(a, b, "答案不同") for a, b in DIFFERENT]
    vectors = ic.embed([q for a, b, _ in pairs for q in (a, b)])
    scored = []
    for n, (a, b, label) in enumerate(pairs):
        u, v = np.array(vectors[2 * n]), np.array(vectors[2 * n + 1])
        scored.append((float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)), label, a, b))
    for sim, label, a, b in sorted(scored, reverse=True):
        print(f"{sim:.3f}  {label}｜{a}｜{b}")

    items = ev.load_eval_set()
    service = pr.Service(retriever)  # 加防护，不用缓存
    records = ev.cached("31_service", items, lambda x: service.answer(x["question"]))
    print(f"\n== 4. 链路追踪：评测集 {len(items)} 题，每一步的用时（毫秒）==")
    spans = defaultdict(list)
    for r in records:
        for s in r["spans"]:
            spans[s["name"]].append(s["ms"])
    total = sum(r["total_ms"] for r in records)
    print(dp.pad("步骤", 10) + "".join(dp.pad(h, 9, True) for h in ("次数", "平均", "中位数", "P95", "占总用时")))
    for name, ms in spans.items():
        print(dp.pad(name, 10) + dp.pad(str(len(ms)), 9, True) + "".join(dp.pad(f"{v:.1f}", 9, True) for v in (
            np.mean(ms), np.median(ms), np.percentile(ms, 95))) + dp.pad(f"{sum(ms) / total:.1%}", 9, True))
    print(dp.pad("合计", 10) + dp.pad(str(len(records)), 9, True) + "".join(dp.pad(f"{v:.1f}", 9, True) for v in (
        np.mean([r["total_ms"] for r in records]), np.median([r["total_ms"] for r in records]),
        np.percentile([r["total_ms"] for r in records], 95))))
    generation = [s for r in records for s in r["spans"] if s["name"] == "生成"]
    tokens = sum(s["gen_ai.usage.output_tokens"] for s in generation)
    print(f"生成：平均输入 {np.mean([s['gen_ai.usage.input_tokens'] for s in generation]):.0f} 个 token、输出 "
          f"{tokens / len(generation):.0f} 个 token；按总用时算，每秒输出 {tokens / sum(s['ms'] for s in generation) * 1000:.1f} 个 token")
    print("一条追踪记录（第 21 题，回答只保留前 40 个字）：")
    sample = dict(next(r for x, r in zip(items, records) if x["id"] == 21))
    sample["answer"], sample["raw"] = sample["answer"][:40] + "……", sample["raw"][:40] + "……"
    print(json.dumps(sample, ensure_ascii=False))

    print("\n== 5. 加了防护以后，正常问题的回答 ==")
    runs = {"主方案": ev.cached("25_main", items, None), "服务（加防护）": [row_of(r) for r in records]}
    answerable = [i for i, x in enumerate(items) if x["evidence"]]
    unanswerable = [i for i, x in enumerate(items) if not x["evidence"]]
    print(dp.pad("做法", 16) + "".join(dp.pad(h, w, True) for h, w in (("关键点", 8), ("引用依据", 10), ("拒答", 6), ("误拒", 6))))
    scores = {}
    for name, rows in runs.items():
        s = scores[name] = [ev.score(x, r, retriever.records) for x, r in zip(items, rows)]
        print(dp.pad(name, 16) + dp.pad(f"{sum(sum(s[i]['hits']) for i in answerable)}/{sum(len(items[i]['keypoints']) for i in answerable)}", 8, True)
              + dp.pad(f"{sum(s[i]['cited_gold'] for i in answerable)}/{sum(len(items[i]['evidence']) for i in answerable)}", 10, True)
              + dp.pad(f"{sum(s[i]['refused'] for i in unanswerable)}/{len(unanswerable)}", 6, True)
              + dp.pad(str(sum(s[i]["refused"] for i in answerable)), 6, True))
    print("服务的结果：" + "，".join(f"{k} {v} 题" for k, v in Counter(r["outcome"] for r in records).items()))
    print("得分变了的题（主方案 → 服务）：")
    for x, a, b in zip(items, *scores.values()):
        if (sum(a["hits"]), a["cited_gold"], a["refused"]) != (sum(b["hits"]), b["cited_gold"], b["refused"]):
            print(f"  [{x['id']}] {x['question']}｜关键点 {sum(a['hits'])} → {sum(b['hits'])}，引用依据 {a['cited_gold']} → "
                  f"{b['cited_gold']}，拒答 {'是' if a['refused'] else '否'} → {'是' if b['refused'] else '否'}")
