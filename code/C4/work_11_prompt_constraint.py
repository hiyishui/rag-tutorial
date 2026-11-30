"""第四章第三节练习 1 参考答案：改写提示词里不写“不要添加”会怎样？

宽松版提示词只要求“保留问题里的数字、条号和法规名称”，没有禁止添加；严格版（11_query_transform.py 的 REWRITE）明确禁止。
比较两版改写在 24 个问题上添加了多少原问题里没有的条号或法规名称，以及检索效果。
运行（在项目根目录）：uv run python code/C4/work_11_prompt_constraint.py
"""

import re
from importlib import import_module

qt = import_module("11_query_transform")
fusion = qt.fusion
LOOSE = ("你是法律检索助手。用户用日常口语提问，而法律条文使用规范的法律用语。"
         "请把下面的问题改写成一句适合在劳动法律法规中检索的查询：换成法律条文中会用的说法，保留问题里的数字、条号和法规名称，不要回答问题。"
         "只输出改写后的查询。\n\n问题：{question}")
REFERENCE = re.compile(r"《[^》]+》|第[零一二三四五六七八九十百0-9]+条")  # 法规名称或条号


def added_references(question, rewritten):
    """改写结果里有、原问题里没有的法规名称和条号。"""
    return [ref for ref in dict.fromkeys(REFERENCE.findall(rewritten)) if ref not in question]


if __name__ == "__main__":
    chunks, items, gold = qt.dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    searcher, n = qt.Searcher(chunks), len(chunks)
    for name, prompt in [("宽松版", LOOSE), ("严格版", qt.REWRITE)]:
        vector_ranks, hybrid_ranks, added = [], [], []
        for q, (question, g) in enumerate(zip(questions, golds)):
            rewritten = qt.chat(prompt.format(question=question))
            refs = added_references(question, rewritten)
            if refs:
                added.append((q + 1, rewritten, refs))
            dense = searcher.dense(rewritten)
            vector_ranks.append(fusion.rank_in(fusion.top(dense, n), g))
            hybrid_ranks.append(fusion.rank_in(searcher.hybrid(rewritten, dense), g))
        print(f"== {name}：{len(added)} 题的改写添加了原问题里没有的法规名称或条号 ==")
        for number, rewritten, refs in added:
            print(f"第 {number} 题 添加了 {'、'.join(refs)}：{rewritten}")
        print(f"向量检索 {fusion.summary(vector_ranks)}；混合检索 {fusion.summary(hybrid_ranks)}（第 1 名命中数 / 前 3 名命中数 / MRR）\n")
