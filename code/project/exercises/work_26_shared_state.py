"""第八章第七节练习 1 参考答案：对话存在哪里？两种错误的做法。

1. 存在全局变量里：界面用最简单的 gr.Interface，启动时建一个 Conversation，所有会话共用。
   用两个 gradio_client 客户端模拟两个用户：甲问劳动合同法第三十九条，乙打开网页后第一句就问“第四十条呢？”。
2. 直接放进 gr.State 的初始值：gr.State(Conversation(retriever))。
约 1 分钟。运行（在 code/project/ 目录下）：uv run python exercises/work_26_shared_state.py
"""

import sys
from pathlib import Path

import gradio as gr
from gradio_client import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import conversation as cv  # noqa: E402
from modules import retrieval as rt  # noqa: E402

PORT = 7861  # 和 main.py web 的 7860 错开，两个可以同时开


if __name__ == "__main__":
    retriever = rt.Retriever()
    shared = cv.Conversation(retriever)  # 错误的做法：整个程序只有这一个对话，所有用户共用

    def respond(message):
        turn = shared.ask(message)
        return (f"（按“{turn.standalone}”检索）" if turn.standalone != message else "") + turn.shown()

    demo = gr.Interface(respond, gr.Textbox(), gr.Textbox())
    demo.launch(server_port=PORT, prevent_thread_lock=True, quiet=True)
    url = f"http://127.0.0.1:{PORT}/"
    first, second = Client(url, verbose=False), Client(url, verbose=False)
    answer = first.predict("劳动合同法第三十九条是怎么规定的？", api_name="/respond")
    print(f"用户甲：劳动合同法第三十九条是怎么规定的？\n助手：{answer[:60]}…")
    answer = second.predict("第四十条呢？", api_name="/respond")
    print(f"\n用户乙（另一个网页，第一句话）：第四十条呢？\n助手：{answer}")
    demo.close()

    try:
        gr.State(cv.Conversation(retriever))
    except TypeError as err:
        print(f"\n直接放进 gr.State 的初始值：{err}\n原因：{err.__cause__}")
