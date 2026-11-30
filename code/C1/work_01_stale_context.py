"""第一章第一节练习 3 参考答案：知识库过期时，开卷也会答错。

对比同一个问题在两种知识库上的回答：
  A. 过期的知识库：只收录了 2020 年的旧司法解释，其中第三十二条第一款已在 2025 年被废止；
  B. 更新后的知识库：补上 2026 年施行的新规、《劳动法》相关条文，以及旧条款被废止的说明。

运行（在项目根目录）：uv run python code/C1/work_01_stale_context.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]  # code/C1/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
load_dotenv(ROOT / ".env")

client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
MODEL = os.environ["MODEL_NAME"]
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}

QUESTION = "我退休后被原单位返聘，加班有加班费吗？"
SYSTEM = (
    "你是劳动法问答助手。只依据<资料>中的法条回答，每个结论后用【《法规名》第X条】注明依据；"
    "资料中找不到依据时，回答“资料中没有找到依据”。"
)
KNOWLEDGE_BASES = {
    "A. 过期的知识库": ["interpretation1_excerpt.txt"],
    "B. 更新后的知识库": [
        "overage_workers_excerpt.txt",
        "labor_law_excerpt.txt",
        "interpretation1_excerpt.txt",
        "interpretation2_excerpt.txt",
    ],
}


def open_book(sources: list[str]) -> str:
    """把指定的资料和问题一起交给模型，返回回答。"""
    context = "\n\n".join((DATA / name).read_text(encoding="utf-8").strip() for name in sources)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{QUESTION}"},
        ],
        temperature=0,
        seed=42,
        **EXTRA,
    )
    return resp.choices[0].message.content


for name, sources in KNOWLEDGE_BASES.items():
    print(f"\n{'=' * 12} {name}（{len(sources)} 份资料）{'=' * 12}")
    print(open_book(sources))
