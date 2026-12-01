"""第八章第五节实验：提示词规则 2 换一种说法，回答会变多少。

规则 2 要求模型只依据资料。第五章第一节的说法是“资料里没有写的内容，包括你自己知道的其他法律规定，一律不写”，
本节改成“只写资料里有的内容，不要补充你自己知道的其他法律规定”。其余规则、资料、问题都不变，
两种说法各回答一遍 24_answers.py 里调用模型的 17 个问题，打印回答不一样的题。要先运行过 main.py build-index；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/24_rule_wording.py
"""

import json
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import generation as gen  # noqa: E402
from modules import retrieval as rt  # noqa: E402

answers = import_module("24_answers")  # 文件名以数字开头，用 import_module 复用它的问题
CH5_RULE = "2. 资料里没有写的内容，包括你自己知道的其他法律规定，一律不写；"
NEW_RULE = "2. 只写资料里有的内容，不要补充你自己知道的其他法律规定；"
CH5_SYSTEM = gen.SYSTEM.replace(NEW_RULE, CH5_RULE)

if __name__ == "__main__":
    assert CH5_SYSTEM != gen.SYSTEM
    retriever = rt.Retriever()
    questions = [x["question"] for x in json.loads(config.TYPICAL.read_text(encoding="utf-8"))]
    questions += [q for items in answers.GROUPS.values() for q, _, _ in items]
    same = 0
    for question in questions:
        context, used = gen.build_context([retriever.records[i] for i, _ in retriever.retrieve(question)["hits"]])
        old, new = (gen.generate(question, context, system)[0] for system in (CH5_SYSTEM, gen.SYSTEM))
        if old == new:
            same += 1
            continue
        print(f"\n【{question}】\n-- 第五章的说法 --\n{gen.render(old, used)}\n-- 本节的说法 --\n{gen.render(new, used)}")
    print(f"\n{len(questions)} 个问题：{same} 个回答一字不差，{len(questions) - same} 个不同")
