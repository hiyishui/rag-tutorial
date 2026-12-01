"""第六章第二节练习 3 参考答案：把第一节的判断口径写进 RAGAS 忠实度第 2 步的提示词，再和作者标注对照。

第 1 步（把回答拆成说法）的提示词不变，直接读缓存；第 2 步换成自定义提示词，要重新调用模型，本机约 7 分钟。
运行（在项目根目录）：uv run python code/C6/work_17_custom_prompt.py
"""

import asyncio
from importlib import import_module

from ragas.metrics.collections import Faithfulness
from ragas.metrics.collections.faithfulness.util import NLIStatementPrompt

vl = import_module("17_ragas_vs_labels")
setup, judge = vl.setup, vl.judge


class LaborLawNLIPrompt(NLIStatementPrompt):
    """只换掉说明文字；输出格式、示例都沿用 RAGAS 原来的。"""

    instruction = ("判断每条说法能否从资料中直接推出（包括简单计算），能推出 verdict 记 1，不能记 0。判断口径：\n"
                   "1. 资料以外的内容，即使是常识或其他法规里的正确规定，也记 0；\n"
                   "2. 把问题里的日常说法对应到资料里的概念（如“国庆节”对应“法定休假日”），记 1；\n"
                   "3. “资料中没有……”这类说明，说的是具体内容而资料里明明有，记 0；说法笼统的记 1；\n"
                   "4. 只看内容，不看引用编号、条号标得对不对。")


async def main():
    rows = [(q, a) for q in setup.load_labels() for a in q["answers"]]
    default = Faithfulness(llm=setup.evaluator())
    custom = Faithfulness(llm=setup.evaluator())
    custom.nli_statement_prompt = LaborLawNLIPrompt()
    for label, metric in [("RAGAS 原来的提示词", default), ("写进第一节口径的提示词", custom)]:
        scores = await vl.score_all(metric, rows)
        print(f"== {label}（得分为 1 记为有依据，不含拿不准的回答）==")
        judge.confusion([(a["label"], vl.verdict(x)) for (_, a), x in zip(rows, scores)])


if __name__ == "__main__":
    asyncio.run(main())
