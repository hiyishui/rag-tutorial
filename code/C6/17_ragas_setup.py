"""第六章第二节示例：RAGAS 上手——配置评判模型，给一个回答算忠实度，并看清它分两步怎么算。

本文件定义本节共用的函数，供其他脚本复用：评判模型 evaluator()、把编好号的资料拆成列表 split_context()。
直接运行时，给第 29 题的 RAG 回答（“一天最多上12小时班”）算忠实度：先看拆出的说法和每条的判断，再看最终得分。
评判模型的回答缓存在 data/C6/cache/ragas_llm/，再次运行时直接读缓存。
运行（在项目根目录）：uv run python code/C6/17_ragas_setup.py
"""

import asyncio
import json
import os
import re
import time
from importlib import import_module

from openai import AsyncOpenAI
from ragas.cache import DiskCacheBackend
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from ragas.metrics.collections.faithfulness.util import (
    NLIStatementInput,
    NLIStatementOutput,
    StatementGeneratorInput,
    StatementGeneratorOutput,
)

es = import_module("16_eval_set")  # 导入时读取 .env；复用第一节的评测集
qt = es.gen.qt
CACHE_DIR = es.ROOT / "data" / "C6" / "cache" / "ragas_llm"
LABELS = es.ROOT / "data" / "C6" / "faithfulness_labels.json"


def evaluator():
    """RAGAS 用的评判模型：本机 Ollama 的 qwen3:8b，走 OpenAI 兼容接口。

    额外的参数会原样传给 chat.completions.create：temperature、seed 和第一节一致，qt.EXTRA 关闭思考。
    cache 把每次调用的结果存到磁盘，同样的提示词再调用时直接读缓存。
    """
    client = AsyncOpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
    return llm_factory(qt.MODEL, client=client, cache=DiskCacheBackend(str(CACHE_DIR)), temperature=0, seed=42, **qt.EXTRA)


def split_context(context):
    """第五章编好号的资料是一段文字（[1] …、[2] …，之间空一行），RAGAS 要的是列表：在每个编号前拆开。"""
    return re.split(r"\n\n(?=\[\d+\] )", context)


def name_of(context_item):
    """一条资料的法规名和条号，如“《中华人民共和国劳动法》第四十一条”。"""
    head, body = context_item.split("\n")[:2]
    return head.split()[1] + re.match(r"第\S+?条", body).group()


def load_labels():
    return json.loads(LABELS.read_text(encoding="utf-8"))


async def steps(metric, question, answer, contexts):
    """按 Faithfulness 的两步，取回拆出的说法和每条的判断。

    用的提示词和 metric.ascore 内部完全一样，所以算过忠实度之后再调用，会直接读缓存。
    """
    step1 = await metric.llm.agenerate(metric.statement_generator_prompt.to_string(
        StatementGeneratorInput(question=question, answer=answer)), StatementGeneratorOutput)
    if not step1.statements:  # 拆不出说法时，ascore 直接返回 NaN，不做第 2 步
        return [], []
    step2 = await metric.llm.agenerate(metric.nli_statement_prompt.to_string(
        NLIStatementInput(context="\n".join(contexts), statements=step1.statements)), NLIStatementOutput)
    return step1.statements, step2.statements


async def main():
    llm = evaluator()
    metric = Faithfulness(llm=llm)
    q = next(x for x in load_labels() if x["id"] == 29)
    answer, contexts = q["answers"][0]["answer"], split_context(q["context"])
    print(f"== 问题 ==\n{q['question']}\n== 回答（第一节的 RAG 回答）==\n{answer}")
    print(f"== 资料 ==\n{'、'.join(name_of(c) for c in contexts)}")

    start = time.perf_counter()
    statements, verdicts = await steps(metric, q["question"], answer, contexts)
    print("\n== 第 1 步：把回答拆成一条条说法 ==")
    for s in statements:
        print(f"- {s}")
    print("\n== 第 2 步：逐条判断能否从资料推出（1 能，0 不能）==")
    for v in verdicts:
        print(f"{v.verdict}  {v.statement}\n   理由：{v.reason}")

    result = await metric.ascore(user_input=q["question"], response=answer, retrieved_contexts=contexts)
    print(f"\n== 忠实度 = 能推出的说法数 / 说法总数 = {result.value:.2f}（用时 {time.perf_counter() - start:.1f} s）==")


if __name__ == "__main__":
    asyncio.run(main())
