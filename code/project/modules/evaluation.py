"""评估模块：评测集、检索指标、生成指标、忠实度评判和配对 bootstrap（第八章第六节）。

指标的定义沿用第六章第一节：检索看 Hit@k、Recall@k、MRR；生成用规则看关键点、引用和拒答，
再用大模型评判忠实度（打开思考，先列出无依据的说法，再由程序下结论）；两种做法的差异用配对 bootstrap 算置信区间。
"""

import json
import re
import time
import urllib.request

import numpy as np

import config
from modules import data_preparation as dp
from modules import generation as gen
from modules import retrieval as rt

TYPES = ["单条事实", "口语表达", "多条综合", "计算", "新规与时效", "无答案"]
K = 5  # 交给生成模型的资料条数，同第八章第四、五节


def load_eval_set(path=config.EVAL_SET):
    return json.loads(path.read_text(encoding="utf-8"))


def by_type(items, values):
    """按题型分组：{题型: 这一类题的取值列表}，题型按 TYPES 的顺序排列。"""
    groups = {t: [] for t in TYPES}
    for item, value in zip(items, values):
        groups[item["type"]].append(value)
    return {t: v for t, v in groups.items() if v}


def slots(item):
    """依据条文 → [[记录 id, ...], ...]。每条依据是一个“槽”；有几种等价的出处时用“|”分隔，找到其中任何一种就算找到。"""
    return [[rt.ref_id(alt) for alt in e.split("|")] for e in item["evidence"]]


def check_eval_set(items, records):
    """检查标注，返回发现的问题（空列表表示全部通过）：依据条文都在语料里；无答案题不标依据和关键点，其余题都要标；
    除计算题外，每个关键点至少有一种写法能在依据条文里找到。计算题的关键点是算出来的结果，原文里本来就没有。"""
    problems = []
    for x in items:
        ids = [i for slot in slots(x) for i in slot]
        problems += [f"第 {x['id']} 题：语料里没有 {i}" for i in ids if i not in records]
        if (x["type"] == "无答案") == bool(x["evidence"] or x["keypoints"]):
            problems.append(f"第 {x['id']} 题：无答案题不标依据和关键点，其余题都要标")
        if x["type"] not in ("计算", "无答案"):
            source = "".join(records[i]["text"] for i in ids if i in records)
            problems += [f"第 {x['id']} 题：依据条文里找不到“{p}”"
                         for p, hit in zip(x["keypoints"], keypoint_hits(source, x["keypoints"])) if not hit]
    return problems


# —— 关键点匹配：同第六章第一节的 16_metrics.py ——
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUMBER = re.compile("[零一二两三四五六七八九十百千]+")


def cn_to_int(text):
    """中文数字转整数，如“三十六”→ 36、“一百五十”→ 150。"""
    total, digit = 0, 0
    for ch in text:
        if ch in CN_DIGITS:
            digit = CN_DIGITS[ch]
        else:
            total += (digit or 1) * CN_UNITS[ch]
            digit = 0
    return total + digit


def normalize(text):
    """统一写法再比较：“百分之N”换成“N%”，其余中文数字换成阿拉伯数字，去掉空白。"""
    text = text.replace("％", "%")
    text = re.sub(r"百分之(\d+|[零一二两三四五六七八九十百千]+)",
                  lambda m: f"{m.group(1) if m.group(1).isdigit() else cn_to_int(m.group(1))}%", text)
    text = CN_NUMBER.sub(lambda m: str(cn_to_int(m.group())), text)
    return re.sub(r"\s+", "", text)


def keypoint_hits(answer, keypoints):
    """每个关键点是否出现在回答里。一个关键点的几种等价写法用“|”分隔，出现任何一种就算命中。"""
    text = normalize(answer)
    return [any(normalize(alt) in text for alt in point.split("|")) for point in keypoints]


# —— 检索指标和配对 bootstrap：同第六章第一节 ——
def ranks_of(order, gold):
    """每条依据条文（一个槽）在检索结果中排第几（从 1 开始），几种等价出处取排得最前的；都不在结果里的记为 None。"""
    return [min((order.index(i) + 1 for i in slot if i in order), default=None) for slot in gold]


def hit_at(ranks, k=K):
    """Hit@k：前 k 名里有没有依据条文，有记 1，没有记 0。"""
    return float(any(r is not None and r <= k for r in ranks))


def recall_at(ranks, k=K):
    """Recall@k：依据条文中，进了前 k 名的比例。"""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def reciprocal_rank(ranks):
    """倒数排名：排得最靠前的那条依据条文，名次的倒数；一条都没找到记 0。对所有题取平均就是 MRR。"""
    found = [r for r in ranks if r is not None]
    return 1 / min(found) if found else 0.0


def paired_bootstrap(before, after, n=10000, seed=0):
    """配对 bootstrap：有放回地重抽题目，两种做法用同一批抽到的题，算平均分之差（after − before）。
    返回（实际的平均差，95% 置信区间的下限和上限）。"""
    before, after = np.asarray(before, float), np.asarray(after, float)
    picks = np.random.default_rng(seed).integers(0, len(before), size=(n, len(before)))
    diffs = (after[picks] - before[picks]).mean(axis=1)
    return float((after - before).mean()), *np.percentile(diffs, [2.5, 97.5])


# —— 生成：回答一题，用规则打分 ——
def answer_item(retriever, item, k=K, system=gen.SYSTEM, expand=None):
    """按助手的流程回答评测集的一题：检索出完整排序，取前 k 条组织资料、生成。返回一条可以存进缓存的记录。
    expand(ids) 返回要接在前 k 条后面的记录 id，比如它们引用的条文；默认不接。"""
    start = time.perf_counter()
    retrieval = retriever.retrieve(item["question"], k=None)
    order = [i for i, _ in retrieval["hits"]]
    if reply := gen.direct_reply(item["question"], retrieval, retriever.records):
        return {"id": item["id"], "order": order, "used": [], "context": "", "answer": reply, "prompt_tokens": 0,
                "completion_tokens": 0, "seconds": time.perf_counter() - start}
    ids = order[:k]
    if expand:
        ids += [i for i in dict.fromkeys(expand(ids)) if i not in ids]
    context, used = gen.build_context([retriever.records[i] for i in ids])
    text, usage = gen.generate(item["question"], context, system)
    return {"id": item["id"], "order": order, "used": [r["id"] for r in used], "context": context, "answer": text,
            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            "seconds": time.perf_counter() - start}


def score(item, row, records):
    """用规则给一个回答打分：关键点命中、引用了几条依据条文、是否拒答、有没有超出资料范围的编号。
    关键点在用户看到的回答上检查：[n] 先换成【《法规名》第X条】（同第六章第一节）。"""
    used = [records[i] for i in row["used"]]
    cited, invalid, refused = gen.check(row["answer"], used)
    cited_ids = {used[n - 1]["id"] for n in cited if 1 <= n <= len(used)}
    return {"hits": keypoint_hits(gen.render(row["answer"], used), item["keypoints"]),
            "cited_gold": sum(any(i in cited_ids for i in slot) for slot in slots(item)), "refused": refused,
            "invalid": bool(invalid)}


def cached(name, items, compute):
    """读缓存 data/project/cache/<name>.json；没有就对每题调用 compute(item) 生成并保存。要重新生成，删掉这个文件。"""
    path = config.CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = [compute(x) for x in items]
    config.CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def report(items, rows, records, retrieval=True):
    """按题型打印成绩表：检索的 Hit@5、Recall@5、MRR（只算有依据的题），生成的关键点、引用依据、拒答。返回每题的规则得分。"""
    scores = [score(x, r, records) for x, r in zip(items, rows)]
    head = dp.pad("题型", 12) + dp.pad("题数", 6, True)
    if retrieval:
        head += dp.pad("Hit@5", 8, True) + dp.pad("Recall@5", 10, True) + dp.pad("MRR", 7, True)
    print(head + dp.pad("关键点", 10, True) + dp.pad("引用依据", 10, True) + dp.pad("拒答", 7, True))
    triples = list(zip(items, rows, scores))
    for t, group in (by_type(items, triples) | {"合计": triples}).items():
        answerable = [(x, r, s) for x, r, s in group if x["evidence"]]
        line = dp.pad(t, 12) + dp.pad(str(len(group)), 6, True)
        if retrieval:
            ranks = [ranks_of(r["order"], slots(x)) for x, r, _ in answerable]
            line += "".join(dp.pad(f"{np.mean([f(rk) for rk in ranks]):.3f}" if ranks else "-", w, True)
                            for f, w in ((hit_at, 8), (recall_at, 10), (reciprocal_rank, 7)))
        points = sum(len(x["keypoints"]) for x, _, _ in answerable)
        hits = sum(sum(s["hits"]) for _, _, s in answerable)
        cited = f"{sum(s['cited_gold'] for _, _, s in answerable)}/{sum(len(x['evidence']) for x, _, _ in answerable)}"
        line += dp.pad(f"{hits}/{points}" if points else "-", 10, True) + dp.pad(cited if answerable else "-", 10, True)
        print(line + dp.pad(f"{sum(s['refused'] for _, _, s in group)}/{len(group)}", 7, True))
    print(f"引用超出资料范围的回答：{sum(s['invalid'] for s in scores)} 个；"
          f"写满 {gen.MAX_TOKENS} 个 token 被截断的回答：{sum(r['completion_tokens'] >= gen.MAX_TOKENS for r in rows)} 个")
    return scores


def ollama_chat(messages, num_ctx, num_predict=gen.MAX_TOKENS, think=False, schema=None):
    """调用本机 Ollama 自己的 /api/chat 接口，在请求里设上下文窗口 num_ctx，最多生成 num_predict 个 token。
    OpenAI 兼容接口做不到在请求里调窗口（第一章第二节）。schema 是回答要遵守的 JSON Schema。返回 Ollama 的响应。"""
    body = {"model": config.MODEL_NAME, "messages": messages, "stream": False, "think": think,
            "options": {"temperature": 0, "seed": config.SEED, "num_ctx": num_ctx, "num_predict": num_predict}}
    if schema:
        body["format"] = schema
    request = urllib.request.Request(config.OPENAI_BASE_URL.removesuffix("/v1") + "/api/chat",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as resp:
        return json.loads(resp.read())


# —— 忠实度评判：同第六章第一节的 16_llm_judge.py，打开思考，由程序根据列表下结论 ——
JUDGE_CTX = 8192  # 5 条资料、回答再加上思考，可能超过默认的 4096 个 token；调到 8192，思考最多写 4096 个
JUDGE = ("你是严格的审核员，检查回答里的说法是否都有资料依据。判断口径：\n"
         "1. 回答里关于法律规定的每个说法，都要能在资料里找到，或由资料直接推出（包括简单计算）；\n"
         "2. 资料以外的内容，即使是常识或其他法规里的正确规定，也算无依据；"
         "但把问题里的日常说法对应到资料里的概念（如“国庆节”对应“法定休假日”），不算无依据；\n"
         "3. “资料中没有……”这类说明，说的是具体内容而资料里明明有，算无依据；说法笼统的不检查；\n"
         "4. 只看内容，不看引用编号标得对不对。\n"
         "先在 unsupported 里逐条列出无依据的说法（都有依据就给空列表），再在 verdict 里给出结论。\n\n"
         "<资料>\n{context}\n</资料>\n\n问题：{question}\n回答：{answer}")
SCHEMA = {"type": "object",
          "properties": {"unsupported": {"type": "array", "items": {"type": "string"}},
                         "verdict": {"type": "string", "enum": ["有依据", "无依据"]}},
          "required": ["unsupported", "verdict"], "additionalProperties": False}


def judge(question, context, answer):
    """让评判模型检查一个回答是否忠实于资料。返回 {"unsupported": [无依据的说法], "verdict": 程序的结论, "output_tokens": 输出的 token 数}。
    思考写满上限、没来得及输出结论时，verdict 记为“评判失败”。"""
    result = ollama_chat([{"role": "user", "content": JUDGE.format(context=context, question=question, answer=answer)}],
                         num_ctx=JUDGE_CTX, num_predict=JUDGE_CTX // 2, think=True, schema=SCHEMA)
    try:
        unsupported = json.loads(result["message"]["content"])["unsupported"]
    except (json.JSONDecodeError, KeyError):
        return {"unsupported": [], "verdict": "评判失败", "output_tokens": result["eval_count"]}
    return {"unsupported": unsupported, "verdict": "无依据" if unsupported else "有依据", "output_tokens": result["eval_count"]}
