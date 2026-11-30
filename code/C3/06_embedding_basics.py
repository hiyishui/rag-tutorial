"""第三章第一节示例：看一看向量长什么样——维数、数值、长度，以及几段文字两两之间的相似度。

运行（在项目根目录）：uv run python code/C3/06_embedding_basics.py
"""

import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]  # code/C3/xxx.py 向上两级是项目根目录
load_dotenv(ROOT / ".env")

client = OpenAI(
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
)
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
TEXTS = {
    "问题": "加班费怎么算？",
    "法条原文": "安排劳动者延长工作时间的，支付不低于工资的百分之一百五十的工资报酬。",
    "英文问法": "How is overtime pay calculated?",
    "无关法条": "女职工生育享受不少于九十天的产假。",
    "日常闲聊": "今天天气不错，适合出去散步。",
}


def embed(texts, model=EMBEDDING_MODEL):
    """返回嵌入服务给出的原始向量，形状为（段数，维数）；每次最多送 32 段。"""
    vectors = []
    for i in range(0, len(texts), 32):
        resp = client.embeddings.create(model=model, input=texts[i : i + 32])
        vectors.extend(item.embedding for item in resp.data)
    return np.array(vectors)


def normalize(vectors):
    """把每个向量除以它自己的长度，长度变成 1；之后两个向量的点积就是余弦相似度。"""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


if __name__ == "__main__":
    names, texts = list(TEXTS), list(TEXTS.values())
    vectors = embed(texts)

    print("== 1. 向量长什么样 ==")
    print(f"形状 {vectors.shape}：{len(texts)} 段文字，每段 {vectors.shape[1]} 个数")
    print(f"“{texts[0]}”的前 6 个数：{np.round(vectors[0, :6], 4)}")
    print(f"每个向量的长度（模）：{np.round(np.linalg.norm(vectors, axis=1), 4)}")

    print("\n== 2. 两两之间的余弦相似度 ==")
    similarity = normalize(vectors) @ normalize(vectors).T
    print("          " + "".join(f"{name:>8}" for name in names))
    for name, row in zip(names, similarity):
        print(f"{name:<6}" + "".join(f"{value:>10.3f}" for value in row))

    print("\n== 3. 长度为 1 的向量：点积、余弦相似度、欧氏距离的关系 ==")
    a, b = vectors[0], vectors[1]
    dot = a @ b
    cosine = dot / (np.linalg.norm(a) * np.linalg.norm(b))
    distance = np.linalg.norm(a - b)
    print(f"“问题”与“法条原文”：点积 {dot:.4f}，余弦相似度 {cosine:.4f}，欧氏距离 {distance:.4f}")
    print(f"欧氏距离的平方 {distance ** 2:.4f}，2 - 2 × 余弦相似度 = {2 - 2 * cosine:.4f}")
