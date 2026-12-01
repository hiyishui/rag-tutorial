"""第五章第二节练习 2 参考答案：存进历史的回答，为什么要去掉引用标记？

5 段对话各跑两遍：一遍在历史里保留给用户看的引用（【《法规名》第X条】），一遍去掉引用标记（15_conversation.strip_citations）。
统计 8 轮追问里，回答的引用无法按 [n] 解析的轮数，并列出这些回答里的引用写法。
运行（在项目根目录）：uv run python code/C5/work_15_history_citations.py
"""

import re
from importlib import import_module

conv = import_module("15_conversation")
gen = conv.gen
MARK = re.compile(r"【[^】]*】|\[\d+\]")  # 回答里出现的各种引用写法

if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    for label, keep_rendered in [("历史里保留引用", True), ("历史里去掉引用", False)]:
        broken = []
        for dialogue in conv.load_dialogues():
            history, carry = [], []
            for k, turn in enumerate(dialogue["turns"]):
                standalone = conv.condense(history, turn["question"])
                reply, docs, _ = conv.answer(retriever, history, turn["question"], standalone, carry)
                if k > 0 and (not gen.cited_numbers(reply) or "【" in reply):
                    broken.append(f"{turn['question']}：{'、'.join(dict.fromkeys(MARK.findall(reply)))}")
                carry = conv.cited(reply, docs)
                kept = gen.render(reply, [names[i] for i in docs]) if keep_rendered else conv.strip_citations(reply)
                history.append((turn["question"], kept))
        print(f"== {label}：8 轮追问里，引用无法按 [n] 解析的有 {len(broken)} 轮 ==")
        for line in broken:
            print(f"  {line}")
