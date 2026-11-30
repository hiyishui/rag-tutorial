"""第一章第二节示例：手写一个最小 RAG。

四步：把三份法规按“条”切块 → 用嵌入模型把每块变成向量 → 按余弦相似度找出与问题最相关的几条
→ 把这几条和问题拼成提示词，让大模型生成带出处的回答。

运行（在项目根目录）：uv run python code/C1/02_minimal_rag.py
"""

import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]  # code/C1/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
load_dotenv(ROOT / ".env")

llm = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
embedder = OpenAI(
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
)
MODEL = os.environ["MODEL_NAME"]
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}

LAWS = ["labor_law.txt", "overage_workers_rules.txt", "paid_leave_regulation.txt"]
ARTICLE = re.compile(r"^(第[一二三四五六七八九十百零]+条)")
HEADING = re.compile(r"^第[一二三四五六七八九十百零]+[章节]")
TOP_K = 3
QUESTIONS = [
    "加班费怎么算？",
    "我退休后被原单位返聘，加班有加班费吗？",
    "我工作满 5 年了，每年能休几天年假？",
]
SYSTEM = (
    "你是劳动法问答助手。只依据<资料>中的法条回答，每个结论后用【《法规名》第X条】注明依据；"
    "资料中找不到依据时，回答“资料中没有找到依据”。"
)


def load_chunks() -> list[dict]:
    """第 1 步 加载与切分：每份法规的第 1 行是法规名，第 2 行是题注；从第 3 行起，每条法条切成一块。"""
    chunks = []
    for name in LAWS:
        lines = (DATA / name).read_text(encoding="utf-8").splitlines()
        for line in lines[2:]:
            if m := ARTICLE.match(line):
                chunks.append({"law": lines[0], "article": m.group(1), "text": line})
            elif chunks and line and not HEADING.match(line):
                chunks[-1]["text"] += "\n" + line  # 同一条的后续段落（款、项）
    return chunks


def embed(texts: list[str]) -> np.ndarray:
    """第 2 步 向量化：每次最多送 32 段文字，返回形状为（段数，向量维数）的矩阵。"""
    vectors = []
    for i in range(0, len(texts), 32):
        resp = embedder.embeddings.create(model=EMBEDDING_MODEL, input=texts[i : i + 32])
        vectors.extend(item.embedding for item in resp.data)
    return np.array(vectors)


def retrieve(question: str, chunks: list[dict], vectors: np.ndarray) -> list[tuple[dict, float]]:
    """第 3 步 检索：计算问题向量与每块向量的余弦相似度，取最高的 TOP_K 块。"""
    q = embed([question])[0]
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(-scores)[:TOP_K]
    return [(chunks[i], float(scores[i])) for i in top]


def generate(question: str, hits: list[tuple[dict, float]]) -> str:
    """第 4 步 增强与生成：把检索到的法条和问题拼成提示词，交给大模型作答。"""
    context = "\n\n".join(chunk["law"] + chunk["text"] for chunk, _ in hits)
    resp = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{question}"},
        ],
        temperature=0,
        seed=42,
        **EXTRA,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    chunks = load_chunks()
    vectors = embed([chunk["text"] for chunk in chunks])  # 建库：离线做一次
    print(f"【建库】{len(LAWS)} 份法规切成 {len(chunks)} 块，向量矩阵形状 {vectors.shape}")
    for question in QUESTIONS:  # 问答：每个问题都检索一次、生成一次
        hits = retrieve(question, chunks, vectors)
        print(f"\n【问题】{question}")
        for chunk, score in hits:
            print(f"【检索】{score:.3f}  {chunk['law']}{chunk['article']}")
        print(f"【回答】{generate(question, hits)}")
