"""第八章第五节练习 2 参考答案：多给模型一些资料，回答会更好吗？

5 个典型请求，比较三种给资料的方式：现在的前 5 条；前 10 条；前 5 条再接上它们引用的条文（第四节练习 3 的做法）。
都经过 build_context 的 3000 字预算，超出的不再加入。看每种方式进了几条、截掉几条、提示词多长，
12 条依据有几条进了资料、几条被引用；再打印请求 2 和请求 5 在后两种方式下的回答。要先运行过 main.py build-index；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_24_more_context.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402

import work_23_expand_refs as refs  # noqa: E402

STRATEGIES = ["前 5 条", "前 10 条", "前 5 条 + 引用"]
SHOW = {2, 5}  # 打印这两个请求在后两种方式下的回答


def candidates(retriever, question, strategy):
    """按给资料的方式，返回交给 build_context 的记录 id，按先后。"""
    hits = [i for i, _ in retriever.retrieve(question, k=10 if strategy == "前 10 条" else 5)["hits"]]
    if strategy == "前 5 条 + 引用":
        for i in list(hits):
            hits += [j for j in refs.references(retriever.records[i], retriever.records) if j not in hits]
    return hits


if __name__ == "__main__":
    retriever = rt.Retriever()
    requests = json.loads(config.TYPICAL.read_text(encoding="utf-8"))
    total = sum(len(x["basis"]) for x in requests)
    for strategy in STRATEGIES:
        sizes, cut, tokens, in_context, cited_basis = [], 0, [], 0, 0
        for x in requests:
            ids = candidates(retriever, x["question"], strategy)
            context, used = gen.build_context([retriever.records[i] for i in ids])
            text, usage = gen.generate(x["question"], context)
            cited, _, _ = gen.check(text, used)
            used_ids = [r["id"] for r in used]
            basis = [rt.ref_id(b) for b in x["basis"]]
            sizes.append(len(used))
            cut += len(ids) - len(used)
            tokens.append(usage.prompt_tokens)
            in_context += sum(b in used_ids for b in basis)
            cited_basis += sum(b in used_ids and used_ids.index(b) + 1 in cited for b in basis)
            if strategy != STRATEGIES[0] and x["id"] in SHOW:
                print(f"【{strategy}｜请求 {x['id']}】资料：" + "；".join(f"[{n}] {i}" for n, i in enumerate(used_ids, 1)))
                print(gen.render(text, used) + "\n")
        print(f"== {strategy}：资料每题 {min(sizes)}–{max(sizes)} 条，预算截掉 {cut} 条；提示词 {min(tokens)}–{max(tokens)} 个 token；"
              f"{total} 条依据进了资料 {in_context} 条，被引用 {cited_basis} 条 ==\n")
