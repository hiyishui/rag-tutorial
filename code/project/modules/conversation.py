"""多轮对话：把追问改写成完整的问题再检索，沿用上一轮引用过的条文，带着最近的历史生成（第八章第七节）。

做法沿用第五章第二节：改写 + 沿用上一轮引用的条文；存进历史的回答去掉引用标记；改写和生成只看最近 HISTORY_TURNS 轮。
和第五章不同的一点：历史里存改写后的问题，而不是用户的原话，见 _finish。
一个 Conversation 对象就是一个会话，历史和沿用的条文都存在它里面，不同会话互不影响。
"""

import re
from dataclasses import dataclass

import config
from modules import generation as gen
from modules import llm
from modules import retrieval as rt

CONDENSE = ("下面是用户和劳动法问答助手的对话，以及用户的新问题。新问题可能省略了前面说过的内容，"
            "或者用了“那”“这期间”“这条”之类的指代。请把新问题改写成一个不看对话也能看懂的完整问题，用于检索法条；"
            "前面说过法规名、新问题只写了条号的，补上法规名。新问题本身已经完整时，原样输出。只输出改写后的问题。\n\n"
            "对话：\n{history}\n\n新问题：{question}")
K = 5  # 检索取前 5 条，同第八章第四、五节
HISTORY_TURNS = 1  # 改写和生成只看最近 1 轮：第五章第二节练习 3 的数据上，只看最近 1 轮最稳


def strip_citations(answer):
    """去掉回答里的引用标记再存进历史，同第五章第二节：下一轮的资料会重新编号，旧编号会让模型混淆。"""
    return re.sub(r"\s*(\[\d+\]|【[^】]*】)", "", answer)


@dataclass
class Turn:
    """一轮问答的结果。"""
    question: str  # 用户的原话
    standalone: str  # 改写后、用来检索的问题
    route: str  # 检索路线
    used: list  # 交给模型的记录
    answer: str  # 模型的原文，引用是 [n]；程序直接回答时是程序的回答
    cited: list  # 回答引用了的记录
    invalid: list  # 超出资料范围的编号
    refused: bool
    note: str | None  # 条号直达、模型却拒答时附上的原文

    def shown(self):
        """给用户看的回答：编号换成法规名和条号；超出范围的编号原样保留；有附注的接在后面。"""
        text = gen.render(self.answer, self.used)
        if self.invalid:
            text += f"\n\n（注意：引用了资料里没有的编号 {'、'.join(f'[{n}]' for n in self.invalid)}，这部分没有核对过）"
        return text + (f"\n\n{self.note}" if self.note else "")


class Conversation:
    def __init__(self, retriever, rewrite=True, carry=True):
        """rewrite、carry 分别控制改写追问、沿用上一轮引用的条文，默认都打开；第七节的实验关掉它们做对照。"""
        self.retriever, self.rewrite, self.use_carry = retriever, rewrite, carry
        self.reset()

    def reset(self):
        """开始新对话：清空历史和沿用的条文。"""
        self.history = []  # [(改写后的问题, 去掉引用的回答)]
        self.carry = []  # 上一轮回答引用过的记录 id

    def condense(self, question):
        """把追问改写成完整的问题；没有历史，或者关掉了改写，就原样返回。"""
        if not self.rewrite or not self.history:
            return question
        lines = [f"{who}：{text}" for q, a in self.history[-HISTORY_TURNS:] for who, text in (("用户", q), ("助手", a[:200]))]
        return llm.chat([{"role": "user", "content": CONDENSE.format(history="\n".join(lines), question=question)}],
                        max_tokens=200).strip()

    def retrieve(self, question, standalone):
        """检索改写后的问题。条号是改写时从前文补进来的、用户原话里没有的，只是交代上下文，
        不能据此走条号直达（只取出那一条）：照常检索加重排。"""
        if rt.parse(standalone)[1] and not rt.parse(question)[1]:
            hits = self.retriever.rerank(standalone, [i for i, _ in self.retriever.hybrid(standalone)])[:K]
            return {"route": "检索 + 重排", "laws": rt.parse(standalone)[0], "hits": hits}
        return self.retriever.retrieve(standalone, K)

    def stream(self, question):
        """回答一个问题，逐步产出 ("rewrite", 改写后的问题)、("text", 一段回答)、("done", Turn)。"""
        standalone = self.condense(question)
        if standalone != question:
            yield "rewrite", standalone
        retrieval = self.retrieve(question, standalone)
        if reply := gen.direct_reply(standalone, retrieval, self.retriever.records):
            yield "text", reply
            yield "done", self._finish(question, standalone, retrieval, [], reply)
            return
        ids = [i for i, _ in retrieval["hits"]]
        if self.use_carry:
            ids += [i for i in self.carry if i not in ids]
        context, used = gen.build_context([self.retriever.records[i] for i in ids])
        messages = gen.messages(question, context)
        past = [m for q, a in self.history[-HISTORY_TURNS:]
                for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
        resp = llm.client.chat.completions.create(model=config.MODEL_NAME, messages=messages[:1] + past + messages[1:],
                                                  temperature=0, seed=config.SEED, max_tokens=gen.MAX_TOKENS, stream=True,
                                                  **llm.EXTRA)
        pieces = []
        for chunk in resp:
            if chunk.choices and (piece := chunk.choices[0].delta.content):
                pieces.append(piece)
                yield "text", piece
        yield "done", self._finish(question, standalone, retrieval, used, "".join(pieces).strip())

    def ask(self, question):
        """不流式地回答一个问题，返回 Turn。"""
        return next(payload for kind, payload in self.stream(question) if kind == "done")

    def _finish(self, question, standalone, retrieval, used, answer):
        """核对引用，记下这一轮，下一轮沿用这一轮引用过的条文。
        历史里存改写后的问题：只看最近 1 轮时，存原话“这期间工资最低多少？”，再下一轮就不知道“这期间”指什么了。"""
        cited, invalid, refused = gen.check(answer, used)
        turn = Turn(question, standalone, retrieval["route"], used, answer, [used[n - 1] for n in cited if n not in invalid],
                    invalid, refused, gen.lookup_note(retrieval, used, refused))
        self.history.append((standalone, strip_citations(answer)))
        self.carry = [r["id"] for r in turn.cited]
        return turn


def cite_lines(turn):
    """回答引用的条文，一行一条，命令行和 Web 界面都用它列出依据。"""
    return [f"[{turn.used.index(r) + 1}] {gen.cite_name(r)}" for r in turn.cited]
