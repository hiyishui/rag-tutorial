"""第八章第七节实验：用 gradio_client 代替浏览器，测一测网页界面。

gradio_client 是 Gradio 官方的 Python 客户端，一个 Client 对象相当于打开了一个网页，有自己的会话。
先在一个会话里连问两轮，看第二轮的回答是怎样一点点显示出来的，追问能不能接上前文；
再开一个新会话问同样的追问，看两个会话的历史会不会串。
要先在另一个终端运行 uv run python main.py web；约 1 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/26_web_check.py
"""

import time

from gradio_client import Client

URL = "http://127.0.0.1:7860/"


def text(message):
    """Gradio 6 返回的消息内容是 [{"type": "text", "text": ...}] 这样的列表，取出其中的文字。"""
    content = message["content"]
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content)


def ask(client, question, history):
    """输入问题并回车，等回答生成完。返回最终的对话历史，以及界面上回答的每一版和它出现的时刻（秒）。"""
    start, versions = time.perf_counter(), []
    for _, history in client.submit(question, history, api_name="/respond"):
        versions.append((time.perf_counter() - start, text(history[-1])))
    return history, versions


if __name__ == "__main__":
    first = Client(URL, verbose=False)
    history, _ = ask(first, "劳动合同法第三十九条是怎么规定的？", [])
    history, versions = ask(first, "第四十条呢？", history)
    print(f"== 1. 会话一的第二轮“第四十条呢？”：界面上的回答先后更新了 {len(versions)} 次 ==")
    for seconds, shown in versions[:3]:
        print(f"{seconds:.1f} 秒：{' '.join(shown.split())}")
    print("…")
    seconds, shown = versions[-1]
    print(f"{seconds:.1f} 秒（最后一次）：\n{shown}")

    second = Client(URL, verbose=False)
    history, _ = ask(second, "第四十条呢？", [])
    print("\n== 2. 会话二：打开网页后第一句就问“第四十条呢？” ==")
    print(text(history[-1]))
