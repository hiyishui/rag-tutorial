"""第四章第五节练习 1 参考答案：上下文里哪一部分在起作用？只加法规名、只加章名、两者都加，分别比较。

《劳动法》分章，另外两部法规不分章，“只加章名”时它们的条文前面什么也不加。
运行（在项目根目录）：uv run python code/C4/work_13_prefix_variants.py
"""

from importlib import import_module

cc = import_module("13_contextual_chunks")


def prefixed(chunk, law=True, chapter=True):
    parts = ([f"《{chunk.metadata['title']}》"] if law else []) + ([chunk.metadata["chapter"]] if chapter and chunk.metadata["chapter"] else [])
    return (" ".join(parts) + "\n" if parts else "") + chunk.page_content


if __name__ == "__main__":
    reranker = cc.cross.load_reranker()
    chunks, questions, golds = cc.load_eval()
    owners = list(range(len(chunks)))
    for label, law, chapter in [("原文", False, False), ("只加法规名", True, False), ("只加章名", False, True), ("法规名和章名都加", True, True)]:
        texts = [prefixed(c, law, chapter) for c in chunks]
        cc.report(label, cc.evaluate(reranker, questions, golds, cc.Index(texts, owners, len(chunks)), texts))
