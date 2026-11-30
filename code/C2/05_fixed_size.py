"""第二章第二节示例：固定长度切分——每隔固定字数切一刀，可以让相邻两块重叠一部分。

运行（在项目根目录）：uv run python code/C2/05_fixed_size.py
"""

from importlib import import_module

why = import_module("05_why_chunk")


def fixed_size_split(text, size, overlap=0):
    """从头开始每 size 个字切一块；相邻两块共享 overlap 个字，所以每次只往后移 size - overlap 个字。

    最后一块的起点要早于 len(text) - overlap，否则这一块会完全落在上一块的重叠部分里。
    例如 fixed_size_split("abcdef", 4, 1) 得到 ["abcd", "def"]；空文本得到 [""]。
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap 必须大于等于 0，并且小于 size")
    step = size - overlap
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def show_answer(chunks, answer):
    """答案句完整地落在哪一块；没有完整落在任何一块时，打印它被切开的地方。"""
    whole = [i for i, chunk in enumerate(chunks) if answer in chunk]
    if whole:
        chunk = chunks[whole[0]]
        heading = why.ARTICLE.findall(chunk[: chunk.index(answer)])
        print(f"答案句完整地落在第 {whole[0]} 块；这一块里答案句前面最近的条号：{heading[-1] if heading else '无'}")
        return
    head = answer[:6]
    i = next(i for i, chunk in enumerate(chunks) if head in chunk)
    print(f"答案句被切开：第 {i} 块结尾 …{chunks[i][-24:]}".replace("\n", "⏎"))
    print(f"              第 {i + 1} 块开头 {chunks[i + 1][:24]}…".replace("\n", "⏎"))


if __name__ == "__main__":
    law = why.read_law("labor_law.txt")
    answer = "法定休假日安排劳动者工作的，支付不低于工资的百分之三百的工资报酬"  # 第四十四条第（三）项
    for size, overlap in [(200, 0), (200, 50)]:
        chunks = fixed_size_split(law, size, overlap)
        aligned = sum(bool(why.ARTICLE.match(chunk)) for chunk in chunks)
        print(f"== 每块 {size} 字，重叠 {overlap} 字：共 {len(chunks)} 块，其中 {aligned} 块恰好从某一条的开头开始 ==")
        show_answer(chunks, answer)
        print()
