"""第五章第二节练习 3 参考答案：对话越长，提示词越长。只保留最近几轮历史，能省多少？会不会答错？

把 5 段对话接成一段 13 轮的长对话：历史和沿用的条文都不清空，就像一个用户连续问了 5 个话题；每段的第一轮是换了话题的完整问题，
其余 8 轮是追问。分别保留全部历史、最近 2 轮、最近 1 轮（改写和生成都只看这几轮），
比较每一轮提示词的 token 数，以及 8 轮追问里交给模型的资料包含正确条文的轮数。
运行（在项目根目录）：uv run python code/C5/work_15_trim_history.py
"""

from importlib import import_module

conv = import_module("15_conversation")
gen = conv.gen

if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    turns = [(k, turn) for dialogue in conv.load_dialogues() for k, turn in enumerate(dialogue["turns"])]  # k 是在原对话里的轮次，0 表示换了新话题
    for keep in [None, 2, 1]:
        history, carry, tokens, hits, misses = [], [], [], 0, []
        for k, turn in turns:
            recent = history if keep is None else history[-keep:]  # 改写和生成都只看最近 keep 轮
            standalone = conv.condense(recent, turn["question"])
            reply, docs, prompt_tokens = conv.answer(retriever, recent, turn["question"], standalone, carry)
            tokens.append(prompt_tokens)
            if k > 0:
                found = names.index(turn["law"] + turn["article"]) in docs
                hits += found
                if not found:
                    misses.append(f"{turn['question']} → {standalone}（资料：{'、'.join(names[i] for i in docs)}）")
            carry = conv.cited(reply, docs)
            history.append((turn["question"], conv.strip_citations(reply)))
        label = "保留全部历史" if keep is None else f"只保留最近 {keep} 轮"
        print(f"{label}：8 轮追问里资料包含正确条文的有 {hits} 轮；各轮提示词的 token 数：{tokens}")
        for miss in misses:
            print(f"  漏掉：{miss}")
