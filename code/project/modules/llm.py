"""调用生成模型：OpenAI 兼容接口，默认是本机 Ollama 的 qwen3:8b。地址、密钥和模型名见 config.py。"""

from openai import OpenAI

import config

client = OpenAI(base_url=config.OPENAI_BASE_URL, api_key=config.OPENAI_API_KEY)
EXTRA = {"reasoning_effort": config.REASONING_EFFORT} if config.REASONING_EFFORT else {}  # .env 里留空时不传这个参数


def chat(messages, **kwargs):
    """调用一次模型（temperature 0，固定 seed），返回回答文本。"""
    resp = client.chat.completions.create(model=config.MODEL_NAME, messages=messages, temperature=0,
                                          seed=config.SEED, **EXTRA, **kwargs)
    return resp.choices[0].message.content
