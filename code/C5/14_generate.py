"""第五章第一节示例：生成——把检索到的条文编好号交给模型，要求每句话标出依据的编号，资料不够时拒答。

本文件定义检索、组织上下文、生成、解析引用等函数，供本节其他脚本复用。
检索沿用第四章的最好做法：条文加上法规名和章名（第四章第五节），混合检索取 20 条，重排后取前 3 条。
直接运行时，用一个问题走一遍完整流程，并看看流式输出的首字延迟。
运行（在项目根目录）：uv run python code/C5/14_generate.py
"""

import logging

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见第四章第二节

import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from importlib import import_module  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "C4"))  # 复用第四章的检索代码
cc = import_module("13_contextual_chunks")
qt, fusion, basics, cross = cc.qt, cc.fusion, cc.basics, cc.cross
TOP_K = 3
REFUSAL = "资料中没有找到依据"
SYSTEM = ("你是劳动法问答助手，只能依据<资料>中编了号的法条回答。要求：\n"
          "1. 每句话末尾用方括号标出依据的资料编号，如 [1] 或 [1][2]；\n"
          "2. 资料里没有写的内容，包括你自己知道的其他法律规定，一律不写；\n"
          "3. 资料只能回答问题的一部分时，只回答这一部分，并说明其余部分资料中没有依据；\n"
          f"4. 资料完全不能回答问题时，只回答“{REFUSAL}”。")
CITATION = re.compile(r"\[(\d+)\]")


class Retriever:
    """第四章的检索链路：加了上下文的条文，混合检索取 20 条，重排后返回前 k 条的下标和重排分数。"""

    def __init__(self):
        self.chunks, _, _ = cc.dist.load_corpus()
        self.texts = [cc.with_context(c) for c in self.chunks]
        self.index = cc.Index(self.texts, list(range(len(self.chunks))), len(self.chunks))
        self.reranker = cross.load_reranker()

    def __call__(self, question, k=TOP_K):
        qv = basics.normalize(basics.embed([question]))[0]
        cand = fusion.rrf([fusion.top(self.index.bm25_scores(question)), fusion.top(self.index.dense_scores(qv))])[0][:fusion.TOP_N]
        order, scores = cross.rerank(self.reranker, question, [self.texts[i] for i in cand])
        return [cand[j] for j in order[:k]], [float(scores[j]) for j in order[:k]]


def build_context(texts):
    """给每条资料编号：[1] 《法规名》 章名 第X条……；编号从 1 开始，按重排分数从高到低排列。"""
    return "\n\n".join(f"[{n}] {text}" for n, text in enumerate(texts, start=1))


def generate(question, context, system=SYSTEM, stream=False):
    """调用生成模型。stream=True 时返回一个逐段产出文字的生成器。"""
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{question}"}]
    resp = qt.llm.chat.completions.create(model=qt.MODEL, messages=messages, temperature=0, seed=42, stream=stream, **qt.EXTRA)
    if stream:
        return (chunk.choices[0].delta.content or "" for chunk in resp if chunk.choices)
    return resp.choices[0].message.content.strip(), resp.usage


def cited_numbers(answer):
    """答案里引用的资料编号（去重，保持出现顺序）。"""
    return list(dict.fromkeys(int(n) for n in CITATION.findall(answer)))


def render(answer, names):
    """把 [n] 换成 【《法规名》第X条】，给用户看。编号超出范围的原样保留，方便发现问题。"""
    return CITATION.sub(lambda m: f"【{names[int(m.group(1)) - 1]}】" if 1 <= int(m.group(1)) <= len(names) else m.group(0), answer)


def load_unanswerable():
    return json.loads((ROOT / "data" / "C5" / "unanswerable_eval.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    retriever = Retriever()
    names = cc.lexical.names_of(retriever.chunks)
    question = "周末加班没有调休，加班费怎么算？"
    docs, scores = retriever(question)
    context = build_context([retriever.texts[i] for i in docs])
    print(f"== 1. 交给模型的资料（重排分数：{'、'.join(f'{s:.3f}' for s in scores)}）==\n{context}")

    answer, usage = generate(question, context)
    print(f"\n== 2. 模型的回答（提示词 {usage.prompt_tokens} 个 token，回答 {usage.completion_tokens} 个 token）==\n{answer}")
    cited = cited_numbers(answer)
    print(f"\n== 3. 解析引用：引用了 {cited}，资料共 {len(docs)} 条 ==\n{render(answer, [names[i] for i in docs])}")

    print("\n== 4. 流式输出：边生成边显示 ==")
    question = "国庆节加班工资是平时的几倍？"  # 换一个问题：同样的提示词再发一次，Ollama 会复用缓存，首字延迟偏小
    docs, _ = retriever(question)
    start, first, pieces = time.perf_counter(), None, []
    for piece in generate(question, build_context([retriever.texts[i] for i in docs]), stream=True):
        if piece and first is None:
            first = time.perf_counter() - start
        pieces.append(piece)
    print(f"{question}\n{''.join(pieces)}")
    print(f"首字延迟 {first:.2f} s，全部生成完 {time.perf_counter() - start:.2f} s，共收到 {len(pieces)} 段")
