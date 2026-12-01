"""第八章第七节实验：改写时补进来的条号，该不该走条号直达？

先问“劳动合同法第三十九条是怎么规定的？”“第四十条呢？”，第三轮问“按这条解除，要给经济补偿吗？”。
第三轮改写后的问题里有法规名和条号。按第四节的规则，这样的问题走条号直达，只取出第四十条；
conversation.py 的做法是：条号是改写时从前文补进来的、用户原话里没有，就照常检索加重排。第三轮用两种做法各回答一次。
约 30 秒。运行（在 code/project/ 目录下）：uv run python experiments/26_route.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import conversation as cv  # noqa: E402
from modules import retrieval as rt  # noqa: E402


class DirectLookup(cv.Conversation):
    """改写后的问题里有法规名和条号，就和第四节一样走条号直达。"""

    def retrieve(self, question, standalone):
        return self.retriever.retrieve(standalone, cv.K)


if __name__ == "__main__":
    retriever = rt.Retriever()
    conv = cv.Conversation(retriever)
    for question in ("劳动合同法第三十九条是怎么规定的？", "第四十条呢？"):
        conv.ask(question)
    for name, cls in (("条号直达", DirectLookup), ("照常检索 + 重排（conversation.py 的做法）", cv.Conversation)):
        variant = cls(retriever)
        variant.history, variant.carry = list(conv.history), list(conv.carry)  # 从同样的前两轮接着问
        turn = variant.ask("按这条解除，要给经济补偿吗？")
        print(f"== {name} ==\n改写：{turn.standalone}\n路线：{turn.route}")
        print(f"交给模型的条文：{'、'.join(r['id'] for r in turn.used)}\n回答：{turn.shown()}\n")
