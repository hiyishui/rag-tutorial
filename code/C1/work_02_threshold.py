"""第一章第二节练习 3 参考答案：给最小 RAG 加一道“相似度阈值”。

检索到的最高分低于阈值时，直接回答“资料中没有找到依据”，不再调用大模型。

运行（在项目根目录）：uv run python code/C1/work_02_threshold.py
"""

from importlib import import_module

# 文件名以数字开头，不能写成 import 语句，改用 import_module 导入
rag = import_module("02_minimal_rag")

# 依据本节观察到的分数：知识库能回答的问题最高分都在 0.58 以上，明显无关的问题都不超过 0.52
THRESHOLD = 0.55
QUESTIONS = [
    "我工作满 5 年了，每年能休几天年假？",
    "个人所得税专项附加扣除有哪些？",
    "怎么申请公租房？",
    "公司裁员，我工作了 3 年 8 个月，能拿多少经济补偿？",
]

chunks = rag.load_chunks()
vectors = rag.embed([chunk["text"] for chunk in chunks])
for question in QUESTIONS:
    hits = rag.retrieve(question, chunks, vectors)
    best_chunk, best_score = hits[0]
    print(f"\n【问题】{question}")
    print(f"【最高分】{best_score:.3f}  {best_chunk['law']}{best_chunk['article']}")
    if best_score < THRESHOLD:
        print("【回答】资料中没有找到依据（最高分低于阈值，没有调用大模型）")
    else:
        print(f"【回答】{rag.generate(question, hits)}")
