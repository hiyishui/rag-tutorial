"""第一章第二节示例：检查环境是否就绪——生成模型、嵌入模型能否调用，上下文窗口是否够大。

运行（在项目根目录）：uv run python code/C1/02_check_env.py
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]  # code/C1/xxx.py 向上两级是项目根目录
DATA = ROOT / "data" / "C1"
load_dotenv(ROOT / ".env")

BASE_URL = os.environ["OPENAI_BASE_URL"]
llm = OpenAI(base_url=BASE_URL, api_key=os.environ["OPENAI_API_KEY"])
# 嵌入服务可以和生成服务分开；EMBEDDING_BASE_URL 留空时沿用生成服务的地址和密钥
embedder = OpenAI(
    base_url=os.getenv("EMBEDDING_BASE_URL") or BASE_URL,
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
)
MODEL = os.environ["MODEL_NAME"]
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
EXTRA = {"reasoning_effort": os.environ["REASONING_EFFORT"]} if os.getenv("REASONING_EFFORT") else {}
LAWS = ["labor_law.txt", "overage_workers_rules.txt", "paid_leave_regulation.txt"]


def ask(prompt: str) -> tuple[str, int]:
    """调用一次生成模型，返回回答和模型实际读入的提示词 token 数。"""
    resp = llm.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, seed=42, **EXTRA
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


print(f"【配置】服务地址 {BASE_URL}；生成模型 {MODEL}；嵌入模型 {EMBEDDING_MODEL}")

# 1. 生成模型：问一个简单问题
start = time.time()
answer, _ = ask("用一句话介绍你自己。")
print(f"【生成模型】{time.time() - start:.1f} 秒，回答：{answer.strip()[:40]}")

# 2. 嵌入模型：把两句话变成向量
resp = embedder.embeddings.create(model=EMBEDDING_MODEL, input=["加班费怎么算", "延长工作时间的工资报酬"])
print(f"【嵌入模型】得到 {len(resp.data)} 个向量，每个 {len(resp.data[0].embedding)} 维")

# 3. 上下文窗口：在约 1.2 万字的资料首尾各放一个“暗号”，看模型能否都读到
laws = "\n\n".join((DATA / name).read_text(encoding="utf-8") for name in LAWS)
prompt = (
    f"<资料>\n【开头暗号：蓝色鲸鱼】\n{laws}\n【结尾暗号：红色火车】\n</资料>\n\n"
    "问题：资料开头的暗号是什么？资料结尾的暗号是什么？看不到就回答“看不到”。"
)
answer, prompt_tokens = ask(prompt)
print(f"【上下文窗口】资料 {len(laws)} 字，模型实际读入 {prompt_tokens} 个 token")
print(f"【上下文窗口】模型回答：{' '.join(answer.split())}")
if "蓝色鲸鱼" in answer:
    print("【上下文窗口】通过：资料首尾都读到了")
else:
    print("【上下文窗口】警告：模型没读到开头的暗号，提示词很可能被截断了，请调大上下文窗口")
