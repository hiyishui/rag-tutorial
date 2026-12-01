"""第五章第二节练习 1 参考答案：对话中途换了话题，拼接历史和改写分别会怎样？

一段 5 轮的对话：第 2、4 轮换了话题（问题本身是完整的），第 3、5 轮是追问。
比较三种做法检索时正确条文排第几：只用最新问题、拼接用户问过的问题、改写成完整问题。
运行（在项目根目录）：uv run python code/C5/work_15_topic_switch.py
"""

from importlib import import_module

conv = import_module("15_conversation")
gen = conv.gen
LAW, LEAVE = "《中华人民共和国劳动法》", "《职工带薪年休假条例》"
DIALOGUE = [("试用期最长能约定多久？", LAW + "第二十一条"), ("工作满10年，年假有几天？", LEAVE + "第三条"),
            ("满20年呢？", LEAVE + "第三条"), ("女职工生孩子能休多少天产假？", LAW + "第六十二条"),
            ("怀孕期间能安排她干重活吗？", LAW + "第六十一条")]

if __name__ == "__main__":
    retriever = gen.Retriever()
    names = gen.cc.lexical.names_of(retriever.chunks)
    history, asked, carry = [], [], []
    print("正确条文排第几（依次是：只用最新问题 / 拼接用户问过的问题 / 改写成完整问题）")
    for question, target in DIALOGUE:
        standalone = conv.condense(history, question)
        asked.append(question)
        ranks = [gen.fusion.rank_in(conv.retrieve(retriever, query), names.index(target)) for query in [question, "".join(asked), standalone]]
        print(f"{question} → {standalone}（{' / '.join(str(r) for r in ranks)}）")
        reply, docs, _ = conv.answer(retriever, history, question, standalone, carry)
        carry = conv.cited(reply, docs)
        history.append((question, conv.strip_citations(reply)))
