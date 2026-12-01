"""第七章第二节练习 2 参考答案：G1 用前 10 条作答，资料里有 5 条标准条文，为什么只答到 1 个方面？

猜测：超龄规定第五条用一句话列举了“劳动报酬、休息休假、劳动安全卫生、工伤保障”，看上去正好是问题的答案，模型照着它总括一句就收尾了。
验证：资料的其余部分不变，只拿掉第五条，再生成一次，看答到几个方面。
运行（在项目根目录）：uv run python code/C7/work_19_umbrella.py
"""

from importlib import import_module

cmp = import_module("19_compare")
gs = cmp.gs

if __name__ == "__main__":
    x = cmp.QUESTIONS[0]
    docs, _ = gs.retriever(x["question"], 10)
    umbrella = gs.names.index("《超龄劳动者基本权益保障暂行规定》第五条")
    for label, chosen in [("原样（10 条）", docs), ("拿掉第五条（9 条）", [i for i in docs if i != umbrella])]:
        answer = gs.answer_with(x["question"], chosen)
        covered, matched = cmp.score(answer, x["aspects"])
        print(f"== {label}：答到 {covered} 个方面，出处对得上 {matched} 个 ==\n{answer}\n")
