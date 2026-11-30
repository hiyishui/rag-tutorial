"""第二章第二节示例：为什么要分块——整篇文档做嵌入会被静默截断，主题混杂的长文本会让相似度失真。

运行（在项目根目录）：uv run python code/C2/05_why_chunk.py
"""

import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]  # code/C2/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
load_dotenv(ROOT / ".env")

embedder = OpenAI(
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
)
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
LAWS = ["labor_law.txt", "overage_workers_rules.txt", "paid_leave_regulation.txt"]
ARTICLE = re.compile(r"^第[一二三四五六七八九十百零]+条", re.M)


def read_law(name):
    return (DATA / name).read_text(encoding="utf-8")


def embed(texts):
    """每次最多送 32 段文字；返回归一化后的向量，两个向量的点积就是余弦相似度。"""
    vectors = []
    for i in range(0, len(texts), 32):
        resp = embedder.embeddings.create(model=EMBEDDING_MODEL, input=texts[i : i + 32])
        vectors.extend(item.embedding for item in resp.data)
    vectors = np.array(vectors)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def count_tokens(text):
    """嵌入接口返回的 usage.prompt_tokens：这段文字实际被模型处理了多少个 token。"""
    return embedder.embeddings.create(model=EMBEDDING_MODEL, input=text).usage.prompt_tokens


def article(law, number):
    """取出某一条的全文（到下一条或下一个章标题为止）。条号要在行首，找不到时 index 会抛出 ValueError。"""
    start = law.index(f"\n{number}") + 1
    end = re.compile(r"^第[一二三四五六七八九十百零]+[条章]", re.M).search(law, start + len(number))
    return law[start : end.start() if end else len(law)].strip()


if __name__ == "__main__":
    law = read_law("labor_law.txt")
    a44 = article(law, "第四十四条")

    print("== 1. 字数与 token 数 ==")
    for text in ["条", "第四十一条", a44, law]:
        print(f"{len(text):5d} 字 → {count_tokens(text):5d} 个 token：{text[:16].replace(chr(10), '⏎')}…")
    by_line = sum(count_tokens(line) - 2 for line in law.splitlines() if line)  # 每次调用另有开头、结尾 2 个特殊 token
    print(f"《劳动法》逐行计数再相加：约 {by_line} 个 token")

    print("\n== 2. 整篇送进去：截断在哪里 ==")
    limit = count_tokens(law)
    if limit > 0.9 * by_line:  # 换用其他嵌入服务时，可能整篇都能处理
        raise SystemExit(f"全文都被处理了（{limit} 个 token），这个嵌入服务没有截断，第 2、3 部分不再演示")
    try:  # Ollama 原生接口有 truncate 参数，试试从 OpenAI 兼容接口传过去
        tokens = embedder.embeddings.create(model=EMBEDDING_MODEL, input=law, extra_body={"truncate": False}).usage.prompt_tokens
        print(f"请求里附带 truncate=False：仍然只处理了 {tokens} 个 token，没有报错")
    except Exception as error:  # 有的服务遇到不认识的参数会报错
        print(f"请求里附带 truncate=False：{type(error).__name__}")
    low, high = 0, len(law)  # 二分查找：最多保留前多少个字
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if count_tokens(law[:mid]) < limit else (low, mid - 1)
    heads = [m for m in ARTICLE.finditer(law)]
    last = [m for m in heads if m.start() < low][-1]
    print(f"只处理了前 {limit} 个 token，相当于前 {low} 个字（全文 {len(law)} 字）")
    print(f"截断点在{last.group()}中间：…{law[low - 20 : low]}‖{law[low : low + 10]}…")
    print(f"之后的 {sum(m.start() > low for m in heads)} 条（共 {len(heads)} 条）不在向量里，"
          f"其中包括第四十四条（从第 {law.index(a44)} 个字开始）")
    half = law[: len(law) // 2]  # 前一半 4253 字，也超过了截断点
    full, cut = embed([law, half + "【后面追加任何内容】"])
    print(f"全文的向量 与 前一半（{len(half)} 字）+任意追加内容 的向量：余弦相似度 {full @ cut:.4f}")

    print("\n== 3. 主题混杂会让相似度失真 ==")
    chapters = {c.split("\n")[0]: c for c in re.split(r"\n(?=第[一二三四五六七八九十]+章)", law)}
    ch3, ch4 = chapters["第三章\u3000劳动合同和集体合同"], chapters["第四章\u3000工作时间和休息休假"]
    question = "周末加班没有调休，加班费怎么算？"
    texts = {"第四十四条": a44, "第四章（工作时间和休息休假）全章": ch4,
             "第三章（劳动合同）+ 第四章": ch3 + "\n" + ch4, "无关条文：第六十二条（产假）": article(law, "第六十二条")}
    vectors = embed([question, *texts.values()])
    print(f"问题：{question}")
    for (name, text), vector in zip(texts.items(), vectors[1:]):
        print(f"  {name:<20} {len(text):5d} 字  相似度 {vectors[0] @ vector:.3f}")
