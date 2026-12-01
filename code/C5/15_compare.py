"""第五章第二节示例：比较几种处理追问的做法——检索时正确条文排第几，交给模型的资料里有没有正确条文。

只用最新的问题；把对话里用户问过的问题全部拼起来；用大模型把追问改写成完整的问题；改写之外，再沿用上一轮回答引用过的条文。
用 data/C5/dialogue_eval.json 的 5 段对话（13 轮，其中 8 轮是追问）。每轮的回答用最后一种做法生成，存进历史供下一轮改写使用。
运行（在项目根目录）：uv run python code/C5/15_compare.py
"""

from importlib import import_module

conv = import_module("15_conversation")
gen = conv.gen
fusion = gen.fusion
METHODS = ["只用最新问题", "拼接用户问过的问题", "改写成完整问题"]

if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    ranks = {m: [] for m in METHODS}
    carried_hits, missed = 0, []
    print(f"== 1. 每一轮追问：改写结果，以及正确条文重排后排第几（依次是：{' / '.join(METHODS)}）==")
    for dialogue in conv.load_dialogues():
        history, asked, carry = [], [], []
        for k, turn in enumerate(dialogue["turns"]):
            question, target = turn["question"], names.index(turn["law"] + turn["article"])
            standalone = conv.condense(history, question)
            asked.append(question)
            reply, docs, _ = conv.answer(retriever, history, question, standalone, carry)  # 改写 + 沿用上一轮引用的条文
            if k > 0:
                for method, query in zip(METHODS, [question, "".join(asked), standalone]):
                    ranks[method].append(fusion.rank_in(conv.retrieve(retriever, query), target))
                carried_hits += target in docs
                if ranks["改写成完整问题"][-1] > gen.TOP_K and target in docs:
                    missed.append((question, standalone, history[:], reply, docs))
                print(f"{question} → {standalone}（{' / '.join(str(ranks[m][-1] or '-') for m in METHODS)}）")
            carry = conv.cited(reply, docs)
            history.append((question, conv.strip_citations(reply)))

    total = len(ranks[METHODS[0]])
    print(f"\n== 2. 汇总：{total} 轮追问 ==")
    for method in METHODS:
        in_context = sum(r is not None and r <= gen.TOP_K for r in ranks[method])
        print(f"{method}：第 1 名命中数 / 前 3 名命中数 / MRR = {fusion.summary(ranks[method])}；"
              f"交给模型的 {gen.TOP_K} 条资料里有正确条文：{in_context}/{total}")
    print(f"改写 + 沿用上一轮引用的条文：交给模型的资料里有正确条文：{carried_hits}/{total}")

    print("\n== 3. 只改写时，正确条文没进前 3 条的追问：两种做法的回答 ==")
    for question, standalone, history, reply, docs in missed:
        only, only_docs, _ = conv.answer(retriever, history, question, standalone)
        print(f"{question}（改写为：{standalone}）")
        print(f"【只改写】{gen.render(only, [names[i] for i in only_docs])}")
        print(f"【改写 + 沿用上一轮引用的条文】{gen.render(reply, [names[i] for i in docs])}")
