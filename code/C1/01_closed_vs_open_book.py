"""第一章第一节示例：同一个问题，闭卷问（只给问题）和开卷问（先给法条再问）有什么不同。

运行（在项目根目录）：uv run python code/C1/01_closed_vs_open_book.py
前提：本机 Ollama 已拉取 qwen3:8b，并已执行 cp .env.example .env。
改用其他 OpenAI 兼容服务时，只需修改 .env 中的地址、密钥和模型名。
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
# REASONING_EFFORT=none 关闭 qwen3 的思考模式；所用服务不支持这个参数时，在 .env 中留空
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}

QUESTION = "我退休后被原单位返聘，加班有加班费吗？"
SOURCES = ["overage_workers_excerpt.txt", "labor_law_excerpt.txt"]
SYSTEM = (
    "你是劳动法问答助手。只依据<资料>中的法条回答，每个结论后用【《法规名》第X条】注明依据；"
    "资料中找不到依据时，回答“资料中没有找到依据”。"
)


def chat(messages: list[dict]) -> tuple[str, int]:
    """调用一次大模型，返回回答文本和整段提示词的 token 数。"""
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0, seed=42, **EXTRA
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


def banner(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


# 1. 闭卷：只把问题交给模型，它只能依靠训练时记住的知识作答
banner("闭卷①：问一条 2026 年施行的新规")
answer, _ = chat([{"role": "user", "content": "《超龄劳动者基本权益保障暂行规定》第九条是怎么规定的？"}])
print(answer)

banner("闭卷②：问真实的问题")
answer, _ = chat([{"role": "user", "content": QUESTION}])
print(answer)

# 2. 开卷：先“查资料”，再把资料和问题一起交给模型。
#    本节由人工挑出相关法条；从下一节开始，这一步交给程序自动完成。
context = "\n\n".join((DATA / name).read_text(encoding="utf-8").strip() for name in SOURCES)
user = f"<资料>\n{context}\n</资料>\n\n问题：{QUESTION}"

banner("开卷：先给法条，再问同一个问题")
answer, prompt_tokens = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
print(answer)

banner("开卷用量")
print(f"资料 {len(SOURCES)} 份，共 {len(context)} 字；整段提示词 {prompt_tokens} 个 token")
